from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np
import torch


@dataclass(frozen=True)
class Scenario:
    edges_cut: list[tuple[str, str]]
    nodes_dropped: list[str]


def apply_disruption(
    G: nx.DiGraph,
    edge_probs: torch.Tensor,
    node_probs: torch.Tensor,
    *,
    k_edges: int = 5,
    k_nodes: int = 2,
) -> tuple[nx.DiGraph, Scenario]:
    """
    Apply top-K cuts/drops to a copy of the graph (never mutate original).
    """

    G_hit = G.copy()
    edges = list(G.edges())
    nodes = list(G.nodes())

    k_edges = max(0, min(int(k_edges), len(edges)))
    k_nodes = max(0, min(int(k_nodes), len(nodes)))

    edge_probs = edge_probs.flatten()
    node_probs = node_probs.flatten()

    edge_idx = torch.topk(edge_probs, k=k_edges).indices.tolist() if k_edges else []
    node_idx = torch.topk(node_probs, k=k_nodes).indices.tolist() if k_nodes else []

    edges_to_cut = [edges[i] for i in edge_idx]
    nodes_to_drop = [nodes[i] for i in node_idx]

    G_hit.remove_edges_from(edges_to_cut)
    G_hit.remove_nodes_from(nodes_to_drop)

    return G_hit, Scenario(edges_cut=edges_to_cut, nodes_dropped=nodes_to_drop)


def encode_scenario(s: Scenario, G: nx.DiGraph) -> torch.Tensor:
    """
    Binary vector over (all edges + all nodes) in the original graph ordering.
    """

    edges = list(G.edges())
    nodes = list(G.nodes())
    edge_index = {e: i for i, e in enumerate(edges)}
    node_index = {n: i for i, n in enumerate(nodes)}

    vec = torch.zeros(len(edges) + len(nodes), dtype=torch.float32)
    for e in s.edges_cut:
        idx = edge_index.get(e)
        if idx is not None:
            vec[idx] = 1.0
    for n in s.nodes_dropped:
        idx = node_index.get(n)
        if idx is not None:
            vec[len(edges) + idx] = 1.0
    return vec.unsqueeze(0)  # (1, scenario_dim)


def _augment(G: nx.DiGraph) -> nx.DiGraph:
    Ga = G.copy()
    Ga.add_node("S")
    Ga.add_node("T")
    for n, d in G.nodes(data=True):
        if d.get("type") == "Source":
            Ga.add_edge("S", n, capacity=1e12)
        if d.get("type") == "Sink":
            Ga.add_edge(n, "T", capacity=1e12)
    return Ga


def _edge_weight(u: str, v: str, d: dict) -> float:
    cap = float(d.get("capacity", 0.0) or 0.0)
    length = float(d.get("length_km", 0.0) or 0.0)
    cap = max(cap, 1e-9)
    return length / cap


def _sample_terminals(G: nx.DiGraph, *, max_each: int = 25) -> tuple[list[str], list[str]]:
    sources = [n for n, d in G.nodes(data=True) if d.get("type") == "Source"]
    sinks = [n for n, d in G.nodes(data=True) if d.get("type") == "Sink"]

    if len(sources) > max_each:
        sources = sorted(sources, key=lambda n: G.out_degree(n), reverse=True)[:max_each]
    if len(sinks) > max_each:
        sinks = sorted(sinks, key=lambda n: G.in_degree(n), reverse=True)[:max_each]
    return sources, sinks


def find_best_reroute_cost(G: nx.DiGraph, *, max_terminals_each: int = 25) -> float:
    """
    Dijkstra reroute on the residual graph.

    For performance, we evaluate a representative subset of source/sink pairs (degree-biased).
    Returns 1.0 when no path exists among sampled pairs (kill-switch in this approximation).
    """

    sources, sinks = _sample_terminals(G, max_each=max_terminals_each)
    if not sources or not sinks:
        return 1.0

    best = float("inf")
    for s in sources:
        for t in sinks:
            try:
                dist = nx.shortest_path_length(G, source=s, target=t, weight=_edge_weight)
                best = min(best, float(dist))
            except nx.NetworkXNoPath:
                continue
            except nx.NodeNotFound:
                continue

    return best if best < float("inf") else 1.0


def compute_damage_score(
    G_original: nx.DiGraph,
    G_disrupted: nx.DiGraph,
    *,
    alpha: float = 0.6,
    beta: float = 0.4,
    reroute_terminals_each: int = 25,
) -> tuple[float, float, float]:
    """
    Score = alpha * deficit + beta * reroute_cost_normalized
    reroute_cost_normalized: clamp to [0,1] with 1.0 meaning "no path / worst"
    """

    # Max-flow deficit
    Ga0 = _augment(G_original)
    Ga1 = _augment(G_disrupted)
    try:
        orig_flow = nx.maximum_flow_value(Ga0, "S", "T", capacity="capacity")
    except Exception:
        orig_flow = 0.0
    try:
        hit_flow = nx.maximum_flow_value(Ga1, "S", "T", capacity="capacity")
    except Exception:
        hit_flow = 0.0

    orig_flow = float(orig_flow)
    hit_flow = float(hit_flow)
    deficit = (orig_flow - hit_flow) / orig_flow if orig_flow > 0 else 0.0
    deficit = float(np.clip(deficit, 0.0, 1.0))

    # Reroute cost (normalized)
    reroute_cost = find_best_reroute_cost(G_disrupted, max_terminals_each=reroute_terminals_each)
    reroute_cost_normalized = float(np.clip(reroute_cost, 0.0, 1.0))

    score = float(alpha) * deficit + float(beta) * reroute_cost_normalized
    return score, deficit, float(reroute_cost)

