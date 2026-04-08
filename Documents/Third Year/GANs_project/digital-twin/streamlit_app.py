from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


APP_ROOT = Path(__file__).resolve().parent
DATA_GRAPH = APP_ROOT / "data" / "graph" / "digital_twin.graphml"
OUT_DIR = APP_ROOT / "outputs"

BASELINE_CSV = OUT_DIR / "vulnerability_baseline.csv"
RANKED_CSV = OUT_DIR / "ranked_scenarios.csv"
TRAIN_LOG = OUT_DIR / "training_log.csv"
FREQ_JSON = OUT_DIR / "frequency.json"
HEATMAP_HTML = OUT_DIR / "vulnerability_heatmap.html"


def _exists_badge(path: Path) -> str:
    return "✅" if path.exists() else "❌"


@st.cache_data
def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _file_status() -> None:
    st.markdown("### Artifact status")
    rows = [
        ("GraphML", DATA_GRAPH),
        ("Baseline CSV", BASELINE_CSV),
        ("Training log", TRAIN_LOG),
        ("Generator weights", OUT_DIR / "generator.pt"),
        ("Ranked scenarios", RANKED_CSV),
        ("Frequency JSON", FREQ_JSON),
        ("Heatmap HTML", HEATMAP_HTML),
    ]
    st.dataframe(
        pd.DataFrame(
            [{"artifact": name, "path": str(p), "exists": _exists_badge(p)} for name, p in rows]
        ),
        use_container_width=True,
        hide_index=True,
    )


def page_overview() -> None:
    st.markdown("## Digital Twin Stress-Tester (Demo)")
    st.write(
        "Use the sidebar to explore baseline vulnerabilities, GAN-ranked scenarios, the heatmap, "
        "and a what-if rerouting test (storm closure)."
    )
    _file_status()


def page_baseline() -> None:
    st.markdown("## Baseline vulnerability results (Phase 2)")
    if not BASELINE_CSV.exists():
        st.error("Missing `outputs/vulnerability_baseline.csv`. Run: `python -m src.phase2_baseline`.")
        return

    df = _read_csv(BASELINE_CSV)
    algo = st.selectbox("Algorithm", sorted(df["algorithm"].unique().tolist()))
    top_k = st.slider("Top K", 5, 100, 20)
    view = df[df["algorithm"] == algo].sort_values("score", ascending=False).head(top_k)
    st.dataframe(view, use_container_width=True, hide_index=True)

    st.markdown("### Quick picks")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Top PageRank nodes**")
        pr = df[df["algorithm"] == "pagerank"].sort_values("score", ascending=False).head(20)
        st.dataframe(pr, use_container_width=True, hide_index=True)
    with c2:
        st.write("**Top betweenness edges**")
        bc = (
            df[df["algorithm"] == "edge_betweenness_centrality"]
            .sort_values("score", ascending=False)
            .head(20)
        )
        st.dataframe(bc, use_container_width=True, hide_index=True)


def page_gan_results() -> None:
    st.markdown("## GAN results (Phase 4–5)")

    if TRAIN_LOG.exists():
        st.markdown("### Training log")
        tl = _read_csv(TRAIN_LOG)
        st.dataframe(tl, use_container_width=True, hide_index=True)
        if {"epoch", "damage_score"}.issubset(tl.columns):
            st.line_chart(tl.set_index("epoch")[["damage_score"]])
        if {"epoch", "realism"}.issubset(tl.columns):
            st.line_chart(tl.set_index("epoch")[["realism"]])
    else:
        st.info("No training log found yet. Run: `python -m src.phase4_train`.")

    if not RANKED_CSV.exists():
        st.error("Missing `outputs/ranked_scenarios.csv`. Run: `python -m src.phase5_inference`.")
        return

    st.markdown("### Ranked disruption scenarios")
    rs = _read_csv(RANKED_CSV)
    top_k = st.slider("Show top K scenarios", 10, 500, 50)
    cols = [c for c in ["score", "deficit", "reroute_cost", "no_reroute", "edges_cut", "nodes_dropped"] if c in rs.columns]
    st.dataframe(rs[cols].head(top_k), use_container_width=True, hide_index=True)

    if "no_reroute" in rs.columns:
        st.metric("No-reroute scenarios", int(rs["no_reroute"].sum()))
    st.metric("Score max", float(rs["score"].max()))


def page_heatmap() -> None:
    st.markdown("## Vulnerability heatmap (HTML)")
    if not HEATMAP_HTML.exists():
        st.error("Missing `outputs/vulnerability_heatmap.html`. Run: `python -m src.phase5_heatmap`.")
        return

    st.write("This is the same interactive HTML map, embedded here.")
    html = HEATMAP_HTML.read_text(encoding="utf-8", errors="ignore")
    st.components.v1.html(html, height=700, scrolling=True)

    with st.expander("Download / open locally"):
        st.code(f"open {HEATMAP_HTML}", language="bash")


def page_whatif() -> None:
    st.markdown("## What-if reroute test (storm closure)")
    st.write(
        "This uses `src.whatif_reroute` logic. For the ocean-route demo, we optionally add a synthetic maritime layer "
        "between selected countries based on geographic distance."
    )

    from_country = st.text_input("From country", "Denmark")
    to_country = st.text_input("To country", "United Arab Emirates")
    storm = st.checkbox("Apply storm closure (remove edges from from-country -> to-country)", True)

    enable_maritime = st.checkbox("Enable synthetic maritime layer", True)
    maritime_countries = st.text_area(
        "Maritime countries (comma-separated)",
        "Denmark,Germany,Netherlands,United Kingdom,France,Spain,Italy,Greece,Turkey,Egypt,Saudi Arabia,Qatar,United Arab Emirates",
        height=80,
    )

    st.markdown("### Routing weights")
    w_cost = st.number_input("w_cost (INR/mt)", value=1.0)
    w_days = st.number_input("w_days (days)", value=1.0)
    w_risk = st.number_input("w_risk (penalize 1-reliability)", value=1000.0)
    w_len = st.number_input("w_len (km)", value=0.0)

    if st.button("Run what-if reroute"):
        import networkx as nx
        from src.whatif_reroute import (
            add_within_country_transfer_edges,
            best_route,
            close_country_pair_edges,
            _coerce_graph_types,
            _pick_node_by_country,
        )

        G0 = nx.read_graphml(DATA_GRAPH)
        G0 = nx.DiGraph(G0)
        G0 = _coerce_graph_types(G0)

        if enable_maritime:
            # reuse the same maritime builder by calling the CLI module's logic indirectly:
            # simplest approach: import and call main-building fragment is not exposed, so we replicate minimal here.
            import math
            import numpy as np

            def hav(lat1, lon1, lat2, lon2):
                R = 6371.0
                p1 = np.radians(lat1)
                p2 = np.radians(lat2)
                dphi = np.radians(lat2 - lat1)
                dl = np.radians(lon2 - lon1)
                a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
                return float(2 * R * np.arcsin(np.sqrt(a)))

            allowed = {c.strip().lower() for c in maritime_countries.split(",") if c.strip()}
            nodes = []
            for n, d in G0.nodes(data=True):
                if str(d.get("country", "")).strip().lower() not in allowed:
                    continue
                lat = float(d.get("lat", 0.0))
                lon = float(d.get("lon", 0.0))
                if not (math.isfinite(lat) and math.isfinite(lon)) or (lat == 0.0 and lon == 0.0):
                    continue
                nodes.append(n)

            added = 0
            for i in range(len(nodes)):
                u = nodes[i]
                du = G0.nodes[u]
                for j in range(i + 1, len(nodes)):
                    v = nodes[j]
                    dv = G0.nodes[v]
                    dist = hav(du.get("lat", 0.0), du.get("lon", 0.0), dv.get("lat", 0.0), dv.get("lon", 0.0))
                    cost = 2.0 * dist
                    days = dist / 800.0
                    for a, b in ((u, v), (v, u)):
                        if G0.has_edge(a, b):
                            continue
                        G0.add_edge(
                            a,
                            b,
                            capacity=20000.0,
                            length_km=dist,
                            cost_inr_per_mt=cost,
                            transit_days=days,
                            reliability=0.97,
                            status="synthetic_maritime",
                        )
                        added += 1
            st.info(f"Added {added} synthetic maritime edges")

        # pick nodes (prefer ports if available; otherwise any)
        try:
            src = _pick_node_by_country(G0, from_country, prefer_type="Sink", require_finite_coords=enable_maritime)
        except Exception:
            src = _pick_node_by_country(G0, from_country, prefer_type=None, require_finite_coords=enable_maritime)
        try:
            dst = _pick_node_by_country(G0, to_country, prefer_type="Sink", require_finite_coords=enable_maritime)
        except Exception:
            dst = _pick_node_by_country(G0, to_country, prefer_type=None, require_finite_coords=enable_maritime)

        st.write(f"**Selected source node**: `{src}` ({G0.nodes[src].get('country')})")
        st.write(f"**Selected destination node**: `{dst}` ({G0.nodes[dst].get('country')})")

        # before
        try:
            before = best_route(G0, src, dst, w_cost=w_cost, w_days=w_days, w_risk=w_risk, w_len=w_len)
            st.success("Route found BEFORE storm")
            st.code(" -> ".join(before.path))
            st.write(
                {
                    "total_cost_inr_per_mt": before.total_cost_inr_per_mt,
                    "total_transit_days": before.total_transit_days,
                    "total_length_km": before.total_length_km,
                    "bottleneck_capacity_mt_day": before.min_capacity_mt_day,
                    "avg_reliability": before.avg_reliability,
                }
            )
        except Exception as e:
            before = None
            st.error(f"No route BEFORE storm. ({type(e).__name__}: {e})")

        G1 = G0.copy()
        if storm:
            removed = close_country_pair_edges(G1, from_country, to_country)
            st.warning(f"Storm closure removed {removed} edges from {from_country} -> {to_country}")

        try:
            after = best_route(G1, src, dst, w_cost=w_cost, w_days=w_days, w_risk=w_risk, w_len=w_len)
            st.success("Route found AFTER storm")
            st.code(" -> ".join(after.path))
            st.write(
                {
                    "total_cost_inr_per_mt": after.total_cost_inr_per_mt,
                    "total_transit_days": after.total_transit_days,
                    "total_length_km": after.total_length_km,
                    "bottleneck_capacity_mt_day": after.min_capacity_mt_day,
                    "avg_reliability": after.avg_reliability,
                }
            )
        except Exception as e:
            st.error(f"No route AFTER storm. ({type(e).__name__}: {e})")
            return

        if before is not None:
            st.markdown("### Impact (After − Before)")
            st.write(
                {
                    "delta_cost_inr_per_mt": after.total_cost_inr_per_mt - before.total_cost_inr_per_mt,
                    "delta_transit_days": after.total_transit_days - before.total_transit_days,
                    "delta_length_km": after.total_length_km - before.total_length_km,
                    "delta_bottleneck_capacity_mt_day": after.min_capacity_mt_day - before.min_capacity_mt_day,
                    "delta_avg_reliability": after.avg_reliability - before.avg_reliability,
                }
            )


def main() -> None:
    st.set_page_config(page_title="Digital Twin Stress-Tester", layout="wide")

    st.sidebar.markdown("## Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Overview", "Baseline (Phase 2)", "GAN Results (Phase 4–5)", "Heatmap", "What-if reroute"],
    )

    if page == "Overview":
        page_overview()
    elif page == "Baseline (Phase 2)":
        page_baseline()
    elif page == "GAN Results (Phase 4–5)":
        page_gan_results()
    elif page == "Heatmap":
        page_heatmap()
    else:
        page_whatif()


if __name__ == "__main__":
    main()

