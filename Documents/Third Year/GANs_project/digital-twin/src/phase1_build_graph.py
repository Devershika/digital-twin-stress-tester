from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd


@dataclass(frozen=True)
class Paths:
    nodes_csv: Path
    edges_csv: Path
    out_graphml: Path


def _normalize_node_type(node_type: str) -> str:
    """
    Map dataset-specific node categories to the spec's {Source, Hub, Sink}.

    Note: your processed CSV currently uses {international_source, import_port}.
    We map:
    - anything containing "source" -> Source
    - anything containing "hub" -> Hub
    - anything containing "port" -> Sink (acts as terminal demand node for max-flow)
    """

    t = (node_type or "").strip().lower()
    if "source" in t:
        return "Source"
    if "hub" in t:
        return "Hub"
    if "port" in t:
        return "Sink"
    # Fallback: treat unknown as Hub to keep graph usable.
    return "Hub"


def _to_float(value, *, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        if isinstance(value, str):
            v = value.strip()
            if v in {"", "--", "nan", "NaN", "None"}:
                return float(default)
            return float(v)
        return float(value)
    except Exception:
        return float(default)


def build_graph(
    nodes_path: Path,
    edges_path: Path,
    *,
    status_filter: str = "operating",
) -> nx.DiGraph:
    nodes = pd.read_csv(nodes_path)
    edges = pd.read_csv(edges_path)

    required_node_cols = {"node_id", "name", "node_type", "latitude", "longitude"}
    required_edge_cols = {"source_id", "target_id", "capacity_mt_day", "length_km", "status"}
    missing_n = required_node_cols - set(nodes.columns)
    missing_e = required_edge_cols - set(edges.columns)
    if missing_n:
        raise ValueError(f"nodes.csv missing columns: {sorted(missing_n)}")
    if missing_e:
        raise ValueError(f"edges.csv missing columns: {sorted(missing_e)}")

    G = nx.DiGraph()

    for _, row in nodes.iterrows():
        node_id = str(row["node_id"])
        G.add_node(
            node_id,
            name=str(row.get("name", "")),
            type=_normalize_node_type(str(row.get("node_type", ""))),
            lat=float(row["latitude"]),
            lon=float(row["longitude"]),
            country=str(row.get("country", "")),
        )

    sf = status_filter.strip().lower()
    for _, row in edges.iterrows():
        status = str(row.get("status", "")).strip().lower()
        if status != sf:
            continue

        u = str(row["source_id"])
        v = str(row["target_id"])
        cap = _to_float(row.get("capacity_mt_day", 0.0), default=0.0)
        length_km = _to_float(row.get("length_km", 0.0), default=-1.0)
        cost_inr_per_mt = _to_float(row.get("cost_inr_per_mt", 0.0), default=0.0)
        transit_days = _to_float(row.get("transit_days", 0.0), default=0.0)
        reliability = _to_float(row.get("reliability", 1.0), default=1.0)

        # Avoid zero-capacity edges causing divide-by-zero in rerouting weights later.
        if cap <= 0 or length_km < 0:
            continue

        G.add_edge(
            u,
            v,
            capacity=cap,
            length_km=length_km,
            cost_inr_per_mt=cost_inr_per_mt,
            transit_days=transit_days,
            reliability=reliability,
            status=status,
        )

    return G


def validate_graph(G: nx.DiGraph) -> dict[str, object]:
    is_connected = nx.is_weakly_connected(G) if G.number_of_nodes() else False
    sources = [n for n, d in G.nodes(data=True) if d.get("type") == "Source"]
    sinks = [n for n, d in G.nodes(data=True) if d.get("type") == "Sink"]

    dead_sources = [n for n in sources if G.out_degree(n) == 0]
    dead_sinks = [n for n in sinks if G.in_degree(n) == 0]

    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "weakly_connected": is_connected,
        "n_sources": len(sources),
        "n_sinks": len(sinks),
        "dead_sources": len(dead_sources),
        "dead_sinks": len(dead_sinks),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: build NetworkX graph and export GraphML.")
    ap.add_argument("--nodes", default="data/processed/nodes.csv")
    ap.add_argument("--edges", default="data/processed/edges.csv")
    ap.add_argument("--status", default="operating", help="Edge status value to include.")
    ap.add_argument("--out", default="data/graph/digital_twin.graphml")
    args = ap.parse_args()

    paths = Paths(
        nodes_csv=Path(args.nodes),
        edges_csv=Path(args.edges),
        out_graphml=Path(args.out),
    )
    paths.out_graphml.parent.mkdir(parents=True, exist_ok=True)

    G = build_graph(paths.nodes_csv, paths.edges_csv, status_filter=args.status)
    nx.write_graphml(G, paths.out_graphml)

    summary = validate_graph(G)
    print(f"Wrote: {paths.out_graphml}")
    print(
        "Graph summary:",
        ", ".join(f"{k}={v}" for k, v in summary.items()),
    )


if __name__ == "__main__":
    main()

