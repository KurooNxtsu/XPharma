<div align="center">

# ⬡ XPharma

### GNN Interpretability Pipeline for BACE-1 Inhibitor Discovery

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![MongoDB](https://img.shields.io/badge/MongoDB-7.0%2B-47A248?style=flat-square&logo=mongodb&logoColor=white)](https://mongodb.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

**Submit a SMILES string. Get atom-level explanations for why your molecule is predicted to inhibit BACE-1.**

[Overview](#overview) · [Architecture](#architecture) · [Pipeline Stages](#pipeline-stages) · [Quick Start](#quick-start) · [API Reference](#api-reference) · [Use Cases](#use-cases) · [Regulatory Alignment](#regulatory-alignment)

---

</div>

## Overview

XPharma is a 7-stage interpretability pipeline that wraps a **chemprop graph neural network** and makes it explainable. It predicts whether a molecule is a BACE-1 (beta-secretase 1) inhibitor, then traces *why* — at the level of individual atoms and molecular fragments — using SHAP attribution, Monte Carlo Tree Search, and an interactive fragment graph.

The result is not just a score. It is a reproducible evidence package: an atom-importance map, a validated explanation, and an interactive visualisation — all persisted to MongoDB and servable via a REST API or a Streamlit UI.

```
Input SMILES  ──►  BACE-1 score  ──►  Fragment attribution  ──►  SHAP atom map  ──►  HTML outputs
```

> **Target**: BACE-1 (beta-site amyloid precursor protein cleaving enzyme 1), a key Alzheimer's disease drug target.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI  :8501                      │
│   Run Pipeline │ History │ Inspect Run │ Search by Score        │
└───────────────────────────┬─────────────────────────────────────┘
                            │  HTTP (requests)
┌───────────────────────────▼─────────────────────────────────────┐
│                      FastAPI backend  :8000                      │
│  POST /run-pipeline │ GET /runs │ GET /runs/{id}/html/{key}      │
└───────┬───────────────────┬──────────────────────┬──────────────┘
        │                   │                      │
   ┌────▼────┐         ┌────▼────┐          ┌──────▼──────┐
   │ stage1  │         │database │          │  outputs/   │
   │ .py     │         │ .py     │          │  *.html     │
   │ (7-stage│         │(MongoDB)│          │             │
   │pipeline)│         └─────────┘          └─────────────┘
   └─────────┘
        │
   ┌────▼──────────────────┐
   │  model (1).pt         │
   │  chemprop GNN weights  │
   └───────────────────────┘
```

### Key files

| File | Role |
|---|---|
| `app.py` | FastAPI server — all HTTP routes, background task runner |
| `stage1.py` | All 7 pipeline stages as importable functions |
| `database.py` | MongoDB read/write helpers (`pymongo`) |
| `schemas.py` | Pydantic request/response models |
| `streamlit_app.py` | Streamlit frontend — 4 pages, connects to FastAPI via HTTP |
| `model (1).pt` | Pre-trained chemprop weights for BACE-1 |
| `outputs/` | Generated HTML artefacts (fragment graph, SHAP map, Stage 7) |

---

## Pipeline Stages

| Stage | Name | What it does | Output |
|---|---|---|---|
| **S0** | BACE-1 prediction | Runs the chemprop GNN on the input SMILES | Score ∈ [0, 1], inhibitor flag, confidence |
| **S1** | Fragment generation | Decomposes the molecule into overlapping substructures via multiple fragmentation strategies | Fragment pool |
| **S2** | Perturbation screening | Scores each fragment by computing the activity delta when it is removed; keeps top-K | Ranked fragment list + score cache |
| **S3** | Fragment graph | Builds an interactive network graph of fragment overlap and score relationships | `fragment_graph.html` |
| **S4** | MCTS | Runs Monte Carlo Tree Search over the fragment graph to find the highest-contributing combination | Best fragment set, best prediction |
| **S5** | SHAP attribution | Runs KernelSHAP on the fragment coalition space to assign importance scores back to individual atoms | Atom-level SHAP values |
| **S6** | Validation | Checks that the explanation is faithful to the model (not a post-hoc rationalisation); computes a faithfulness grade | Validation result, pass/fail |
| **S7** | Visualisation | Renders the SHAP atom map and full composite report as self-contained HTML files | `shap_map.html`, `stage7_output.html` |

All stage outputs are persisted to MongoDB and re-servable at any time via `GET /runs/{run_id}/html/{file_key}`.

---

## Quick Start

### Prerequisites

- Python 3.10+
- MongoDB 7.0+ running locally on port 27017
- `git`

### 1. Clone and install

```bash
git clone https://github.com/your-org/xpharma.git
cd xpharma

pip install -r requirements.txt
```

<details>
<summary>requirements.txt (expand)</summary>

```
fastapi>=0.111.0
uvicorn[standard]>=0.29.0
streamlit>=1.35.0
pymongo>=4.7.0
chemprop>=2.0.0
torch>=2.1.0
rdkit>=2023.9.0
shap>=0.45.0
numpy>=1.26.0
pandas>=2.2.0
requests>=2.31.0
pyvis>=0.3.2
plotly>=5.20.0
pydantic>=2.6.0
```

</details>

### 2. Start MongoDB

```bash
# macOS (Homebrew)
brew services start mongodb-community

# Ubuntu / Debian
sudo systemctl start mongod

# Windows
net start MongoDB
```

### 3. Start the FastAPI backend

```bash
uvicorn app:app --reload --port 8000
```

API docs available at `http://localhost:8000/docs`.

### 4. Start the Streamlit frontend

```bash
# In a second terminal
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

### One-command start (Windows)

Double-click `run_server.bat` — it launches both services in separate terminal windows.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/run-pipeline` | Submit a SMILES string; returns `run_id` immediately |
| `GET` | `/runs` | List recent runs (default: last 20) |
| `GET` | `/runs/{run_id}` | Full result document for one run |
| `GET` | `/runs/{run_id}/html/fragment_graph` | Serve the interactive fragment graph |
| `GET` | `/runs/{run_id}/html/shap_map` | Serve the SHAP atom map |
| `GET` | `/runs/{run_id}/html/stage7_output` | Serve the full Stage 7 report |
| `GET` | `/search?min_score=0.5&max_score=1.0` | Filter runs by BACE-1 score range |

### Example: submit a molecule

```bash
curl -X POST http://localhost:8000/run-pipeline \
  -H "Content-Type: application/json" \
  -d '{
    "smiles": "O=C(O)C[C@@H](O)C[C@@H](O)CCc1c(-c2ccc(F)cc2)c(F)c2cc(F)ccc2n1",
    "top_k": 15,
    "n_rollouts": 60,
    "n_shap_samples": 512,
    "use_greedy": true
  }'
```

```json
{
  "run_id": "run_20240522_143022",
  "message": "Pipeline started. Poll /runs/{run_id} for status.",
  "status": "running"
}
```

### RunRequest parameters

| Parameter | Type | Default | Range | Description |
|---|---|---|---|---|
| `smiles` | `str` | required | — | SMILES string of the molecule |
| `top_k` | `int` | `15` | 5–30 | Top fragments retained after Stage 2 |
| `n_rollouts` | `int` | `60` | 10–500 | MCTS rollouts for Stage 4 |
| `n_shap_samples` | `int` | `512` | 64–4096 | KernelSHAP coalitions for Stage 5 |
| `use_greedy` | `bool` | `true` | — | Greedy search (fast) vs full MCTS |

---

## Use Cases

### In drug discovery

| Problem | How XPharma addresses it |
|---|---|
| **Hit-to-lead ranking** | Submit a compound library; rank by BACE-1 score and filter by validation grade before committing to synthesis |
| **SAR attribution** | SHAP atom maps show exactly which substructures drive activity — replacing manual pattern matching |
| **Scaffold hopping** | The fragment graph exposes structurally distinct fragments with equivalent predicted activity |
| **Toxicophore flagging** | Substructures with strongly negative SHAP scores are both activity-suppressing and structurally suspicious |
| **Lead series de-risking** | Faithfulness validation distinguishes genuine learned SAR from GNN shortcut artefacts |
| **Model audit** | Run a known inactive scaffold — if it scores high, the model has a dataset bias that needs addressing |

### Example problem framings

These are questions this system can answer directly, given a SMILES string:

- *"Which atoms are responsible for BACE-1 binding in this molecule?"* → SHAP atom map
- *"Is fragment F improving or hurting potency?"* → SHAP sign and magnitude on that fragment
- *"Can I replace the fluorophenyl ring and keep activity?"* → MCTS trajectory + fragment graph
- *"Why does the model predict this scaffold as active?"* → Faithfulness grade + Stage 7 report
- *"Prioritise these 50 analogues for the synthesis queue"* → Batch submit → search by score
- *"Does this lead have any structural alert risk?"* → Negative SHAP regions mapped to known toxicophores

### What this system is not for

XPharma is a single-target, 2D GNN interpretability tool. It is not suited for:

- Multi-target or polypharmacology optimisation
- 3D binding pose or docking analysis
- ADMET profiling (LogP, solubility, CYP inhibition, hERG)
- PK/PD modelling
- Targets other than BACE-1 (without retraining)

---

## Regulatory Alignment

XPharma is designed to produce the evidence artefacts required by key pharma-sector AI frameworks.

### FDA — Principles for AI/ML-Based Software as a Medical Device (2021)

The FDA's guidance requires that AI systems used in drug development be **transparent** and that predictions be **explainable to reviewers**. XPharma satisfies this through:

- SHAP-based atom-level attribution (explainability)
- Stage 6 faithfulness validation (explanation reliability)
- MongoDB audit trail of every run (reproducibility)
- Reproducible HTML outputs re-servable at any time (documentation)

### ICH M7 (Genotoxic Impurities) and Q3D (Elemental Impurities)

Both frameworks require structural alert justification for compounds in a development programme. Negative SHAP values on a substructure provide a machine-learning-backed argument that the fragment is penalised by the model — supporting (not replacing) the computational justification section of a regulatory submission.

### EU AI Act — Annex III (High-Risk AI in Healthcare)

AI systems used in healthcare decisions are classified as high-risk under Annex III, requiring:

| Requirement | XPharma mechanism |
|---|---|
| Logging and audit trail | MongoDB with timestamps, inputs, and all stage outputs |
| Human oversight | Streamlit UI exposes all intermediate results; no auto-decisions |
| Explainability | SHAP maps, fragment graph, faithfulness grade |
| Reproducibility | Run ID links permanently to all HTML outputs |

>  XPharma is a research and decision-support tool. It does not replace regulatory toxicology, clinical evaluation, or expert medicinal chemistry judgement.

---

## Streamlit UI Pages

| Page | Function |
|---|---|
|  Run Pipeline | SMILES input form with parameter controls; submits to FastAPI; pre-loaded example molecules |
|  History | Table of all runs with score progress bars, status badges, and summary metrics |
|  Inspect Run | 4-tab view: Summary (score bars + stage timeline) · Fragment Graph · SHAP Map · Stage 7 Output — with auto-refresh while running |
|  Search by Score | Score range slider → filtered results table + distribution chart |

---

## Project Structure

```
xpharma/
├── app.py                  # FastAPI server and pipeline runner
├── stage1.py               # All 7 pipeline stages
├── database.py             # MongoDB helpers
├── schemas.py              # Pydantic models
├── streamlit_app.py        # Streamlit frontend
├── run_server.bat          # Windows: start both services
├── model (1).pt            # Pre-trained chemprop weights
├── requirements.txt
├── outputs/
│   ├── fragment_graph.html # Interactive fragment network
│   ├── shap_map.html       # Atom-level SHAP colouring
│   └── stage7_output.html  # Full composite report
└── README.md
```

---

## Configuration

| Variable | Default | Override |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` | Environment variable |
| `API_BASE` (Streamlit) | `http://localhost:8000` | Edit top of `streamlit_app.py` |
| `OUTPUT_DIR` | `./outputs` | Set in `stage1.py` |
| `MODEL_PATH` | `./model (1).pt` | Set in `stage1.py` |

---

## Deployment

For production, bind both services to `0.0.0.0` and update `API_BASE`:

```bash
# Backend
uvicorn app:app --host 0.0.0.0 --port 8000

# Frontend
streamlit run streamlit_app.py \
  --server.port 8501 \
  --server.address 0.0.0.0
```

If the frontend and backend run on different machines, add CORS middleware to `app.py`:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://your-streamlit-host:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a pull request

Please include a test SMILES run and the resulting Stage 7 output in the PR description for any changes to the pipeline stages.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

- [chemprop](https://github.com/chemprop/chemprop) — Message-passing neural network for molecular property prediction
- [SHAP](https://github.com/shap/shap) — KernelSHAP for model-agnostic attribution
- [RDKit](https://www.rdkit.org) — Cheminformatics and molecule rendering
- [pyvis](https://pyvis.readthedocs.io) — Interactive network graph visualisation
- [FastAPI](https://fastapi.tiangolo.com) and [Streamlit](https://streamlit.io) — Backend and frontend frameworks

---

<div align="center">
<sub>Built for BACE-1 · Extensible to other GNN targets · Designed for medicinal chemists and ML engineers</sub>
</div>
