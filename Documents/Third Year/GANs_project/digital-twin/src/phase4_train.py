from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd
import torch
import torch.nn as nn
from tqdm import trange

from .phase3_discriminator import SiameseDiscriminator
from .phase3_generator import Generator
from .phase3_simulation import Scenario, apply_disruption, compute_damage_score, encode_scenario


def _coerce_graph_types(G: nx.DiGraph) -> nx.DiGraph:
    for _, _, d in G.edges(data=True):
        for k in ("capacity", "length_km"):
            try:
                d[k] = float(d.get(k, 0.0))
            except Exception:
                d[k] = 0.0
    return G


def _sample_scenario_from_probs(
    G: nx.DiGraph,
    edge_probs: torch.Tensor,
    node_probs: torch.Tensor,
    *,
    k_edges: int,
    k_nodes: int,
) -> tuple[Scenario, torch.Tensor]:
    """
    Sample edges/nodes without replacement using probabilities as weights.
    Returns (scenario, log_prob_sum) for REINFORCE-style updates.
    """

    edges = list(G.edges())
    nodes = list(G.nodes())

    ep = edge_probs.flatten().clamp(1e-6, 1 - 1e-6)
    np_ = node_probs.flatten().clamp(1e-6, 1 - 1e-6)

    k_edges = max(0, min(int(k_edges), len(edges)))
    k_nodes = max(0, min(int(k_nodes), len(nodes)))

    # Use multinomial (weights) to sample indices without replacement.
    edge_idx = torch.multinomial(ep, num_samples=k_edges, replacement=False) if k_edges else torch.tensor([])
    node_idx = torch.multinomial(np_, num_samples=k_nodes, replacement=False) if k_nodes else torch.tensor([])

    edges_cut = [edges[int(i)] for i in edge_idx.tolist()] if k_edges else []
    nodes_dropped = [nodes[int(i)] for i in node_idx.tolist()] if k_nodes else []

    # Log-prob of chosen items under normalized weights.
    edge_w = ep / ep.sum()
    node_w = np_ / np_.sum()
    logp = torch.tensor(0.0, device=edge_probs.device)
    if k_edges:
        logp = logp + torch.log(edge_w[edge_idx]).sum()
    if k_nodes:
        logp = logp + torch.log(node_w[node_idx]).sum()

    return Scenario(edges_cut=edges_cut, nodes_dropped=nodes_dropped), logp


def _synthetic_real_scenarios(G: nx.DiGraph, *, n: int, k_edges: int, k_nodes: int) -> list[torch.Tensor]:
    """
    Until real historical outage vectors are provided, create geographically-plausible-ish
    scenarios by sampling within a random country (falls back to global if unavailable).
    """

    nodes = list(G.nodes())
    countries = [G.nodes[n].get("country", "") for n in nodes]
    country_to_nodes: dict[str, list[str]] = {}
    for node_id, c in zip(nodes, countries, strict=False):
        c = str(c or "").strip()
        country_to_nodes.setdefault(c, []).append(node_id)

    all_edges = list(G.edges())
    edge_by_country: dict[str, list[tuple[str, str]]] = {}
    for u, v in all_edges:
        cu = str(G.nodes[u].get("country", "")).strip()
        cv = str(G.nodes[v].get("country", "")).strip()
        c = cu if cu and cu == cv else ""
        edge_by_country.setdefault(c, []).append((u, v))

    scenarios: list[torch.Tensor] = []
    for _ in range(n):
        c = random.choice(list(country_to_nodes.keys()))
        cand_nodes = country_to_nodes.get(c, []) or nodes
        cand_edges = edge_by_country.get(c, []) or all_edges

        nodes_dropped = random.sample(cand_nodes, k=min(k_nodes, len(cand_nodes)))
        edges_cut = random.sample(cand_edges, k=min(k_edges, len(cand_edges)))

        s = Scenario(edges_cut=edges_cut, nodes_dropped=nodes_dropped)
        scenarios.append(encode_scenario(s, G))
    return scenarios


def train(
    G: nx.DiGraph,
    *,
    n_epochs: int,
    noise_dim: int,
    k_edges: int,
    k_nodes: int,
    realism_weight: float,
    lr: float,
    device: str,
    out_dir: Path,
) -> None:
    edges = list(G.edges())
    nodes = list(G.nodes())
    scenario_dim = len(edges) + len(nodes)

    generator = Generator(noise_dim=noise_dim, n_edges=len(edges), n_nodes=len(nodes)).to(device)
    discriminator = SiameseDiscriminator(scenario_dim=scenario_dim).to(device)

    opt_G = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    real_scenarios = _synthetic_real_scenarios(G, n=256, k_edges=k_edges, k_nodes=k_nodes)
    ones = torch.ones((1, 1), device=device)
    zeros = torch.zeros((1, 1), device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict] = []

    for epoch in trange(n_epochs, desc="training"):
        # ----- Discriminator step -----
        z = torch.randn((1, noise_dim), device=device)
        edge_p, node_p = generator(z)

        # Deterministic top-K for discriminator "fake" example (stable target).
        G_hit, fake_s = apply_disruption(G, edge_p.detach().cpu(), node_p.detach().cpu(), k_edges=k_edges, k_nodes=k_nodes)
        fake_vec = encode_scenario(fake_s, G).to(device)
        real_vec = random.choice(real_scenarios).to(device)

        real_score = discriminator(real_vec, real_vec)
        fake_score = discriminator(fake_vec, real_vec)
        loss_D = bce(real_score, ones) + bce(fake_score, zeros)
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- Generator step (REINFORCE-style) -----
        z = torch.randn((1, noise_dim), device=device)
        edge_p, node_p = generator(z)
        sampled_s, logp = _sample_scenario_from_probs(G, edge_p, node_p, k_edges=k_edges, k_nodes=k_nodes)
        G_hit = G.copy()
        G_hit.remove_edges_from(sampled_s.edges_cut)
        G_hit.remove_nodes_from(sampled_s.nodes_dropped)

        score, deficit, reroute = compute_damage_score(G, G_hit)
        fake_vec = encode_scenario(sampled_s, G).to(device)
        real_vec = random.choice(real_scenarios).to(device)
        realism = discriminator(fake_vec, real_vec)

        reward = float(score) + float(realism_weight) * float(realism.item())
        reward_t = torch.tensor(reward, dtype=torch.float32, device=device)
        loss_G = -(reward_t * logp)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        if epoch % 25 == 0 or epoch == n_epochs - 1:
            log_rows.append(
                {
                    "epoch": epoch,
                    "damage_score": float(score),
                    "deficit": float(deficit),
                    "reroute_cost": float(reroute),
                    "realism": float(realism.item()),
                    "loss_D": float(loss_D.item()),
                    "loss_G": float(loss_G.item()),
                }
            )

    # Save artifacts
    torch.save(generator.state_dict(), out_dir / "generator.pt")
    torch.save(discriminator.state_dict(), out_dir / "discriminator.pt")
    pd.DataFrame(log_rows).to_csv(out_dir / "training_log.csv", index=False)
    print(f"Wrote: {out_dir / 'generator.pt'}")
    print(f"Wrote: {out_dir / 'discriminator.pt'}")
    print(f"Wrote: {out_dir / 'training_log.csv'} ({len(log_rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4: train adversarial GAN (demo-friendly defaults).")
    ap.add_argument("--graphml", default="data/graph/digital_twin.graphml")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--noise-dim", type=int, default=128)
    ap.add_argument("--k-edges", type=int, default=5)
    ap.add_argument("--k-nodes", type=int, default=2)
    ap.add_argument("--realism-weight", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    G = nx.read_graphml(Path(args.graphml))
    if not isinstance(G, nx.DiGraph):
        G = nx.DiGraph(G)
    G = _coerce_graph_types(G)

    train(
        G,
        n_epochs=args.epochs,
        noise_dim=args.noise_dim,
        k_edges=args.k_edges,
        k_nodes=args.k_nodes,
        realism_weight=args.realism_weight,
        lr=args.lr,
        device=args.device,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()

