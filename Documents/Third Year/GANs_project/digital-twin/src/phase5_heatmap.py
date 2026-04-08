from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import folium
import networkx as nx


def _coerce_node_types(G: nx.DiGraph) -> nx.DiGraph:
    for _, d in G.nodes(data=True):
        for k in ("lat", "lon"):
            try:
                d[k] = float(d.get(k, 0.0))
            except Exception:
                d[k] = 0.0
    return G


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5: generate vulnerability heatmap (folium).")
    ap.add_argument("--graphml", default="data/graph/digital_twin.graphml")
    ap.add_argument("--freq", default="outputs/frequency.json")
    ap.add_argument("--out", default="outputs/vulnerability_heatmap.html")
    ap.add_argument("--min-heat", type=float, default=0.10, help="Only plot edges above this frequency.")
    args = ap.parse_args()

    G = nx.read_graphml(Path(args.graphml))
    if not isinstance(G, nx.DiGraph):
        G = nx.DiGraph(G)
    G = _coerce_node_types(G)

    payload = json.loads(Path(args.freq).read_text())
    n_runs = int(payload.get("n_runs", 1))
    edge_frequency = payload.get("edge_frequency", {})

    m = folium.Map(location=[20, 0], zoom_start=2, tiles="cartodbpositron")

    for key, count in edge_frequency.items():
        try:
            u, v = key.split("__", 1)
        except ValueError:
            continue
        if not (G.has_node(u) and G.has_node(v)):
            continue

        heat = float(count) / float(n_runs) if n_runs else 0.0
        if heat < float(args.min_heat):
            continue

        color = "red" if heat > 0.6 else "orange" if heat > 0.3 else "yellow"
        u_data = G.nodes[u]
        v_data = G.nodes[v]
        u_lat, u_lon = u_data.get("lat", 0.0), u_data.get("lon", 0.0)
        v_lat, v_lon = v_data.get("lat", 0.0), v_data.get("lon", 0.0)
        if not all(map(math.isfinite, [u_lat, u_lon, v_lat, v_lon])):
            continue
        folium.PolyLine(
            [(u_lat, u_lon), (v_lat, v_lon)],
            color=color,
            weight=2 + heat * 6,
            opacity=0.8,
            tooltip=f"heat={heat:.3f} ({count}/{n_runs})",
        ).add_to(m)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_path))
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

