## Digital Twin Stress-Tester (GAN)

Implements the system described in `DigitalTwin_Developer_Spec`:

- **Phase 1**: Build a directed weighted NetworkX graph from `data/processed/nodes.csv` and `data/processed/edges.csv`
- **Phase 2**: Baseline vulnerability analysis (centrality, articulation points, max-flow/min-cut, PageRank)
- **Phase 3–5**: Adversarial GAN training + scenario ranking + heatmap report

### Quickstart

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Validate data:

```bash
python -c "import pandas as pd; n=pd.read_csv('data/processed/nodes.csv'); e=pd.read_csv('data/processed/edges.csv'); print(n.shape, e.shape); print(n['node_type'].value_counts().to_dict())"
```

Run phases:

```bash
python -m src.phase1_build_graph
python -m src.phase2_baseline
```

Train + rank scenarios (demo defaults):

```bash
python -m src.phase4_train --epochs 200
python -m src.phase5_inference --runs 2000
python -m src.phase5_heatmap
```

### Streamlit demo app

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Outputs:

- `data/graph/digital_twin.graphml`
- `outputs/vulnerability_baseline.csv`
- `outputs/generator.pt` / `outputs/discriminator.pt` / `outputs/training_log.csv`
- `outputs/ranked_scenarios.csv` / `outputs/frequency.json`
- `outputs/vulnerability_heatmap.html`

### Dataset note (important)

Your processed data uses `node_type` values like `international_source` and `import_port`.
To make max-flow work without additional demand labels, Phase 1 maps:

- `*source*` → `Source`
- `*port*` → `Sink`


