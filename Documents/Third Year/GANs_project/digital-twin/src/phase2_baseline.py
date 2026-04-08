from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def _as_float(d: dict, key: str, default: float = 0.0) -> float:
    v = d.get(key, default)
    try:
        return float(v)
    except Exception:
        return float(default)


def _coerce_graph_types(G: nx.DiGraph) -> nx.DiGraph:
    """
    GraphML loads node/edge attrs as strings; coerce numeric attrs back to floats.
    """

    for _, d in G.nodes(data=True):
        if "lat" in d:
            d["lat"] = _as_float(d, "lat")
        if "lon" in d:
            d["lon"] = _as_float(d, "lon")
        if "type" in d:
            d["type"] = str(d["type"])

    for _, _, d in G.edges(data=True):
        d["capacity"] = _as_float(d, "capacity")
        d["length_km"] = _as_float(d, "length_km")
    return G


def _augment_for_flow(G: nx.DiGraph) -> nx.DiGraph:
    Ga = G.copy()
    Ga.add_node("SUPER_SOURCE")
    Ga.add_node("SUPER_SINK")

    for n, d in G.nodes(data=True):
        if d.get("type") == "Source":
            Ga.add_edge("SUPER_SOURCE", n, capacity=1e12)
        if d.get("type") == "Sink":
            Ga.add_edge(n, "SUPER_SINK", capacity=1e12)

    return Ga


def run_baseline(G: nx.DiGraph, *, top_k: int = 20) -> pd.DataFrame:
    rows: list[dict] = []

    # Algorithm 1: edge betweenness centrality
    centrality = nx.edge_betweenness_centrality(G, weight="length_km")
    for (u, v), score in sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_k]:
        rows.append(
            {
                "element_id": f"{u}__{v}",
                "element_type": "edge",
                "algorithm": "edge_betweenness_centrality",
                "score": float(score),
            }
        )

    # Algorithm 2: articulation points (undirected)
    G_undirected = G.to_undirected()
    for n in nx.articulation_points(G_undirected):
        rows.append(
            {
                "element_id": str(n),
                "element_type": "node",
                "algorithm": "articulation_point",
                "score": 1.0,
            }
        )

    # Algorithm 3: max-flow / min-cut on super source/sink
    Ga = _augment_for_flow(G)
    try:
        flow_val = nx.maximum_flow_value(Ga, "SUPER_SOURCE", "SUPER_SINK", capacity="capacity")
        cut_val, partition = nx.minimum_cut(Ga, "SUPER_SOURCE", "SUPER_SINK", capacity="capacity")
        rows.append(
            {
                "element_id": "SUPER_SOURCE->SUPER_SINK",
                "element_type": "graph",
                "algorithm": "max_flow_value",
                "score": float(flow_val),
            }
        )
        rows.append(
            {
                "element_id": "SUPER_SOURCE->SUPER_SINK",
                "element_type": "graph",
                "algorithm": "min_cut_value",
                "score": float(cut_val),
            }
        )

        # Extract cut-set edges for interpretability
        reachable, non_reachable = partition
        cutset = [
            (u, v)
            for u in reachable
            for v in Ga.successors(u)
            if v in non_reachable and Ga.has_edge(u, v)
        ]
        for (u, v) in cutset[: max(50, len(cutset))]:
            if u == "SUPER_SOURCE" or v == "SUPER_SINK":
                continue
            rows.append(
                {
                    "element_id": f"{u}__{v}",
                    "element_type": "edge",
                    "algorithm": "min_cut_edge",
                    "score": float(_as_float(Ga.edges[u, v], "capacity", 0.0)),
                }
            )
    except Exception:
        # If there are no sinks/sources (or disconnected), still emit a row so the output is stable.
        rows.append(
            {
                "element_id": "SUPER_SOURCE->SUPER_SINK",
                "element_type": "graph",
                "algorithm": "max_flow_value",
                "score": 0.0,
            }
        )

    # Algorithm 4: PageRank (capacity-weighted)
    # Note: PageRank requires positive weights; ensure capacities are positive.
    pagerank = nx.pagerank(G, weight="capacity")
    for n, score in sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:top_k]:
        rows.append(
            {
                "element_id": str(n),
                "element_type": "node",
                "algorithm": "pagerank",
                "score": float(score),
            }
        )

    df = pd.DataFrame(rows)
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
    df = df.sort_values(["algorithm", "score"], ascending=[True, False]).reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: baseline vulnerability analysis.")
    ap.add_argument("--graphml", default="data/graph/digital_twin.graphml")
    ap.add_argument("--out", default="outputs/vulnerability_baseline.csv")
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    graphml_path = Path(args.graphml)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    G = nx.read_graphml(graphml_path)
    if not isinstance(G, nx.DiGraph):
        G = nx.DiGraph(G)
    G = _coerce_graph_types(G)

    df = run_baseline(G, top_k=args.top_k)
    df.to_csv(out_path, index=False)
    print(f"Wrote: {out_path} ({len(df)} rows)")

    # Minimal validation printouts for presentation/debugging.
    n_sources = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "Source")
    n_sinks = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "Sink")
    print(f"Graph: nodes={G.number_of_nodes()} edges={G.number_of_edges()} sources={n_sources} sinks={n_sinks}")
    print("Top PageRank nodes:")
    print(df[df["algorithm"] == "pagerank"].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

