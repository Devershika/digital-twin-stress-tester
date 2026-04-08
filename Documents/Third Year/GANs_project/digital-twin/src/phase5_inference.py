from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import pandas as pd
import torch
from tqdm import trange

from .phase3_generator import Generator
from .phase3_simulation import apply_disruption, compute_damage_score


def _coerce_graph_types(G: nx.DiGraph) -> nx.DiGraph:
    for _, _, d in G.edges(data=True):
        for k in ("capacity", "length_km"):
            try:
                d[k] = float(d.get(k, 0.0))
            except Exception:
                d[k] = 0.0
    return G


def run_inference(
    G: nx.DiGraph,
    generator: Generator,
    *,
    n_runs: int,
    noise_dim: int,
    k_edges: int,
    k_nodes: int,
) -> tuple[pd.DataFrame, dict[tuple[str, str], int], dict[str, int]]:
    generator.eval()

    results: list[dict] = []
    edge_frequency: dict[tuple[str, str], int] = {}
    node_frequency: dict[str, int] = {}

    with torch.no_grad():
        for _ in trange(n_runs, desc="inference"):
            z = torch.randn((1, noise_dim))
            edge_p, node_p = generator(z)
            G_hit, scenario = apply_disruption(G, edge_p.cpu(), node_p.cpu(), k_edges=k_edges, k_nodes=k_nodes)
            score, deficit, reroute = compute_damage_score(G, G_hit)

            results.append(
                {
                    "score": float(score),
                    "deficit": float(deficit),
                    "reroute_cost": float(reroute),
                    "edges_cut": str(scenario.edges_cut),
                    "nodes_dropped": str(scenario.nodes_dropped),
                    "no_reroute": bool(reroute >= 1.0),
                }
            )

            for e in scenario.edges_cut:
                edge_frequency[e] = edge_frequency.get(e, 0) + 1
            for n in scenario.nodes_dropped:
                node_frequency[n] = node_frequency.get(n, 0) + 1

    df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
    return df, edge_frequency, node_frequency


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5: run trained generator for scenario ranking.")
    ap.add_argument("--graphml", default="data/graph/digital_twin.graphml")
    ap.add_argument("--weights", default="outputs/generator.pt")
    ap.add_argument("--out", default="outputs/ranked_scenarios.csv")
    ap.add_argument("--out-freq", default="outputs/frequency.json")
    ap.add_argument("--runs", type=int, default=2000)
    ap.add_argument("--noise-dim", type=int, default=128)
    ap.add_argument("--k-edges", type=int, default=5)
    ap.add_argument("--k-nodes", type=int, default=2)
    args = ap.parse_args()

    graphml_path = Path(args.graphml)
    weights_path = Path(args.weights)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    G = nx.read_graphml(graphml_path)
    if not isinstance(G, nx.DiGraph):
        G = nx.DiGraph(G)
    G = _coerce_graph_types(G)

    edges = list(G.edges())
    nodes = list(G.nodes())
    generator = Generator(noise_dim=args.noise_dim, n_edges=len(edges), n_nodes=len(nodes))
    generator.load_state_dict(torch.load(weights_path, map_location="cpu"))

    df, edge_freq, node_freq = run_inference(
        G,
        generator,
        n_runs=args.runs,
        noise_dim=args.noise_dim,
        k_edges=args.k_edges,
        k_nodes=args.k_nodes,
    )

    df.to_csv(out_path, index=False)
    print(f"Wrote: {out_path} ({len(df)} rows)")

    # Save frequencies in a simple JSON-serializable shape.
    import json

    freq_out = Path(args.out_freq)
    payload = {
        "n_runs": int(args.runs),
        "edge_frequency": {f"{u}__{v}": int(c) for (u, v), c in edge_freq.items()},
        "node_frequency": {str(n): int(c) for n, c in node_freq.items()},
    }
    freq_out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote: {freq_out}")


if __name__ == "__main__":
    main()

