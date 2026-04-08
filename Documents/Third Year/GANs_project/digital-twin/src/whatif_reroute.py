from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import networkx as nx
import numpy as np

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    # Earth radius in km
    R = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * R * np.arcsin(np.sqrt(a)))


def _as_float(d: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(d.get(key, default))
    except Exception:
        return float(default)


def _coerce_graph_types(G: nx.DiGraph) -> nx.DiGraph:
    for _, d in G.nodes(data=True):
        d["country"] = str(d.get("country", "") or "")
        d["type"] = str(d.get("type", "") or "")
        for k in ("lat", "lon"):
            try:
                v = float(d.get(k, 0.0))
                d[k] = v if math.isfinite(v) else 0.0
            except Exception:
                d[k] = 0.0
    for _, _, d in G.edges(data=True):
        for k, default in (
            ("capacity", 0.0),
            ("length_km", 0.0),
            ("cost_inr_per_mt", 0.0),
            ("transit_days", 0.0),
            ("reliability", 1.0),
        ):
            d[k] = _as_float(d, k, default=default)
    return G


def _pick_node_by_country(
    G: nx.DiGraph,
    country: str,
    *,
    prefer_type: str | None = "Sink",
    require_finite_coords: bool = False,
) -> str:
    c = country.strip().lower()
    candidates = [n for n, d in G.nodes(data=True) if str(d.get("country", "")).strip().lower() == c]
    if not candidates:
        raise ValueError(f"No nodes found for country={country!r}")
    if prefer_type:
        preferred = [n for n in candidates if str(G.nodes[n].get("type", "")) == prefer_type]
        if preferred:
            candidates = preferred
    if require_finite_coords:
        filtered = []
        for n in candidates:
            d = G.nodes[n]
            lat = float(d.get("lat", 0.0))
            lon = float(d.get("lon", 0.0))
            if math.isfinite(lat) and math.isfinite(lon) and not (lat == 0.0 and lon == 0.0):
                filtered.append(n)
        if filtered:
            candidates = filtered
    # Prefer nodes with more connections (likely hubs/ports).
    candidates = sorted(candidates, key=lambda n: (G.degree(n), G.in_degree(n) + G.out_degree(n)), reverse=True)
    return str(candidates[0])


def _route_weight(d: dict, *, w_cost: float, w_days: float, w_risk: float, w_len: float) -> float:
    cost = _as_float(d, "cost_inr_per_mt", 0.0)
    days = _as_float(d, "transit_days", 0.0)
    rel = _as_float(d, "reliability", 1.0)
    length = _as_float(d, "length_km", 0.0)
    risk = max(0.0, 1.0 - rel)
    return w_cost * cost + w_days * days + w_risk * risk + w_len * length


@dataclass(frozen=True)
class PathMetrics:
    path: list[str]
    total_cost_inr_per_mt: float
    total_transit_days: float
    total_length_km: float
    min_capacity_mt_day: float
    avg_reliability: float


def _path_metrics(G: nx.DiGraph, path: list[str]) -> PathMetrics:
    costs = []
    days = []
    lengths = []
    caps = []
    rels = []
    for u, v in zip(path, path[1:], strict=False):
        d = G.edges[u, v]
        costs.append(_as_float(d, "cost_inr_per_mt", 0.0))
        days.append(_as_float(d, "transit_days", 0.0))
        lengths.append(_as_float(d, "length_km", 0.0))
        caps.append(_as_float(d, "capacity", 0.0))
        rels.append(_as_float(d, "reliability", 1.0))

    return PathMetrics(
        path=path,
        total_cost_inr_per_mt=float(np.sum(costs)),
        total_transit_days=float(np.sum(days)),
        total_length_km=float(np.sum(lengths)),
        min_capacity_mt_day=float(np.min(caps)) if caps else 0.0,
        avg_reliability=float(np.mean(rels)) if rels else 1.0,
    )


def best_route(
    G: nx.DiGraph,
    src: str,
    dst: str,
    *,
    w_cost: float,
    w_days: float,
    w_risk: float,
    w_len: float,
) -> PathMetrics:
    def weight(u: str, v: str, d: dict) -> float:
        return _route_weight(d, w_cost=w_cost, w_days=w_days, w_risk=w_risk, w_len=w_len)

    path = nx.shortest_path(G, src, dst, weight=weight)
    return _path_metrics(G, path)


def close_country_pair_edges(G: nx.DiGraph, from_country: str, to_country: str) -> int:
    fc = from_country.strip().lower()
    tc = to_country.strip().lower()
    to_remove = []
    for u, v in G.edges():
        cu = str(G.nodes[u].get("country", "")).strip().lower()
        cv = str(G.nodes[v].get("country", "")).strip().lower()
        if cu == fc and cv == tc:
            to_remove.append((u, v))
    G.remove_edges_from(to_remove)
    return len(to_remove)

def add_within_country_transfer_edges(
    G: nx.DiGraph,
    *,
    transfer_cost_inr_per_mt: float = 0.0,
    transfer_transit_days: float = 0.0,
    transfer_reliability: float = 0.999,
    transfer_capacity_mt_day: float = 1e12,
) -> int:
    """
    Add synthetic intra-country "transfer" edges so multi-hop routing is possible even when the
    raw dataset is sparse (e.g., mostly Source->Port edges).
    """

    country_to_nodes: dict[str, list[str]] = {}
    for n, d in G.nodes(data=True):
        c = str(d.get("country", "")).strip().lower()
        if not c:
            continue
        country_to_nodes.setdefault(c, []).append(str(n))

    added = 0
    for nodes in country_to_nodes.values():
        if len(nodes) < 2:
            continue
        # Connect all nodes in the same country (dense but manageable at this scale).
        for i in range(len(nodes)):
            u = nodes[i]
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                if not G.has_edge(u, v):
                    G.add_edge(
                        u,
                        v,
                        capacity=transfer_capacity_mt_day,
                        length_km=0.0,
                        cost_inr_per_mt=transfer_cost_inr_per_mt,
                        transit_days=transfer_transit_days,
                        reliability=transfer_reliability,
                        status="synthetic_transfer",
                    )
                    added += 1
                if not G.has_edge(v, u):
                    G.add_edge(
                        v,
                        u,
                        capacity=transfer_capacity_mt_day,
                        length_km=0.0,
                        cost_inr_per_mt=transfer_cost_inr_per_mt,
                        transit_days=transfer_transit_days,
                        reliability=transfer_reliability,
                        status="synthetic_transfer",
                    )
                    added += 1
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description="What-if reroute: close route and find alternate path + cost/capacity impact.")
    ap.add_argument("--graphml", default="data/graph/digital_twin.graphml")
    ap.add_argument("--from-country", default="Denmark")
    ap.add_argument("--to-country", default="United Arab Emirates")
    ap.add_argument("--from-node", default=None)
    ap.add_argument("--to-node", default=None)
    ap.add_argument("--prefer-node-type", default="Sink", help="When choosing a node by country, prefer this node type (e.g., Sink for ports).")
    ap.add_argument("--storm-close-country-pair", action="store_true", help="Remove edges from from-country -> to-country (storm closes that corridor).")
    ap.add_argument("--undirected", action="store_true", help="Route on an undirected view of the network.")
    ap.add_argument(
        "--enable-country-transfers",
        action="store_true",
        help="Add synthetic intra-country transfer edges to allow multi-hop routing.",
    )
    ap.add_argument(
        "--enable-maritime",
        action="store_true",
        help="Add synthetic maritime edges between port (Sink) nodes based on geographic distance.",
    )
    ap.add_argument(
        "--maritime-countries",
        default="Denmark,Germany,Netherlands,United Kingdom,France,Spain,Italy,Greece,Turkey,Egypt,Saudi Arabia,Qatar,United Arab Emirates",
        help="Comma-separated list of countries whose ports get maritime links.",
    )
    ap.add_argument("--maritime-cost-inr-per-km-mt", type=float, default=2.0)
    ap.add_argument("--maritime-speed-km-per-day", type=float, default=800.0)
    ap.add_argument("--maritime-reliability", type=float, default=0.97)
    ap.add_argument("--maritime-capacity-mt-day", type=float, default=20000.0)
    ap.add_argument("--w-cost", type=float, default=1.0)
    ap.add_argument("--w-days", type=float, default=1.0)
    ap.add_argument("--w-risk", type=float, default=1000.0, help="Risk penalty per unit (1-reliability).")
    ap.add_argument("--w-len", type=float, default=0.0)
    args = ap.parse_args()

    G0 = nx.read_graphml(Path(args.graphml))
    if not isinstance(G0, nx.DiGraph):
        G0 = nx.DiGraph(G0)
    G0 = _coerce_graph_types(G0)

    if args.enable_country_transfers:
        added = add_within_country_transfer_edges(G0)
        print(f"Added {added} intra-country transfer edges")

    if args.enable_maritime:
        # Connect nodes (ports/fields/etc.) between selected countries with distance-based edges.
        allowed = {c.strip().lower() for c in str(args.maritime_countries).split(",") if c.strip()}
        ports = []
        for n, d in G0.nodes(data=True):
            if str(d.get("country", "")).strip().lower() not in allowed:
                continue
            lat = float(d.get("lat", 0.0))
            lon = float(d.get("lon", 0.0))
            if not (math.isfinite(lat) and math.isfinite(lon)) or (lat == 0.0 and lon == 0.0):
                continue
            ports.append(n)
        added = 0
        for i in range(len(ports)):
            u = ports[i]
            du = G0.nodes[u]
            for j in range(i + 1, len(ports)):
                v = ports[j]
                dv = G0.nodes[v]
                dist = _haversine_km(du.get("lat", 0.0), du.get("lon", 0.0), dv.get("lat", 0.0), dv.get("lon", 0.0))
                cost = float(args.maritime_cost_inr_per_km_mt) * dist
                days = dist / max(float(args.maritime_speed_km_per_day), 1e-6)
                for a, b in ((u, v), (v, u)):
                    if G0.has_edge(a, b):
                        continue
                    G0.add_edge(
                        a,
                        b,
                        capacity=float(args.maritime_capacity_mt_day),
                        length_km=dist,
                        cost_inr_per_mt=cost,
                        transit_days=days,
                        reliability=float(args.maritime_reliability),
                        status="synthetic_maritime",
                    )
                    added += 1
        print(f"Added {added} maritime edges among {len(ports)} ports")

    prefer_type = str(args.prefer_node_type) if args.prefer_node_type else None
    require_coords = bool(args.enable_maritime)
    src = args.from_node or _pick_node_by_country(
        G0, args.from_country, prefer_type=prefer_type, require_finite_coords=require_coords
    )
    dst = args.to_node or _pick_node_by_country(
        G0, args.to_country, prefer_type=prefer_type, require_finite_coords=require_coords
    )
    print(f"Selected src={src} ({G0.nodes[src].get('country')})  dst={dst} ({G0.nodes[dst].get('country')})")

    # Optionally route on undirected view (but keep edge attributes).
    if args.undirected:
        G0 = nx.DiGraph(G0.to_undirected())

    try:
        before = best_route(
            G0,
            src,
            dst,
            w_cost=args.w_cost,
            w_days=args.w_days,
            w_risk=args.w_risk,
            w_len=args.w_len,
        )
        print("\n=== Best route BEFORE storm ===")
        print("Path:", " -> ".join(before.path))
        print(
            f"Total cost (INR/mt): {before.total_cost_inr_per_mt:.2f} | "
            f"Transit days: {before.total_transit_days:.2f} | "
            f"Length km: {before.total_length_km:.2f} | "
            f"Bottleneck capacity (mt/day): {before.min_capacity_mt_day:.2f} | "
            f"Avg reliability: {before.avg_reliability:.3f}"
        )
    except nx.NetworkXNoPath:
        before = None
        print("\nNo route exists BEFORE storm for this src/dst.")

    G1 = G0.copy()
    removed = 0
    if args.storm_close_country_pair:
        removed = close_country_pair_edges(G1, args.from_country, args.to_country)
        print(f"\nStorm closure: removed {removed} edges from {args.from_country} -> {args.to_country}")

    try:
        after = best_route(
            G1,
            src,
            dst,
            w_cost=args.w_cost,
            w_days=args.w_days,
            w_risk=args.w_risk,
            w_len=args.w_len,
        )
        print("\n=== Best ALTERNATE route AFTER storm ===")
        print("Path:", " -> ".join(after.path))
        print(
            f"Total cost (INR/mt): {after.total_cost_inr_per_mt:.2f} | "
            f"Transit days: {after.total_transit_days:.2f} | "
            f"Length km: {after.total_length_km:.2f} | "
            f"Bottleneck capacity (mt/day): {after.min_capacity_mt_day:.2f} | "
            f"Avg reliability: {after.avg_reliability:.3f}"
        )
    except nx.NetworkXNoPath:
        print("\nNo alternate route exists AFTER storm for this src/dst (kill-switch for this pair).")
        return

    if before is not None:
        print("\n=== Impact summary (After - Before) ===")
        print(f"Δ cost (INR/mt): {after.total_cost_inr_per_mt - before.total_cost_inr_per_mt:+.2f}")
        print(f"Δ transit days: {after.total_transit_days - before.total_transit_days:+.2f}")
        print(f"Δ length km: {after.total_length_km - before.total_length_km:+.2f}")
        print(f"Δ bottleneck capacity (mt/day): {after.min_capacity_mt_day - before.min_capacity_mt_day:+.2f}")
        print(f"Δ avg reliability: {after.avg_reliability - before.avg_reliability:+.3f}")


if __name__ == "__main__":
    main()

