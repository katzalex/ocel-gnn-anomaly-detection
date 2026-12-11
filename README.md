# OCEL-GNN: Structural Process Anomaly Detection in Data-Scarce Environments

**Synthetic BPMN 2.0 → OCEL 2.0 Simulation & Heterogeneous Graph Attention Networks (GAT)**

[![CI](https://github.com/katzalex/ocel-gnn-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/katzalex/ocel-gnn-anomaly-detection/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-HeteroGAT-3C2179?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Central Research Question:** *How well do Graph Neural Networks recognize structural optimization potentials in BPMN process models represented as graphs—even when historical event logs do not exist?*

---

## Context & Submission Note

This repository contains the reproducible simulation, heterogeneous graph learning, and process-anomaly analysis pipeline from our graduate research paper ***"Digitalization with GNNs: Structural Process Optimization in Data-Scarce Environments"*** (University of Applied Sciences Munich — *Hochschule München*, Module *IT Infrastructure / Process-Guided Networks*, supervised by **Prof. Dr.-Ing. Rainer Schmidt**, June 2025).

Traditional process mining presupposes thousands of historical execution traces. Many critical organizational workflows—such as project-based academic hiring at Hochschule München (2–5 executions/year per department)—suffer from both **Data Scarcity** (too few real cases for statistical mining) and **Context Scarcity** (fragmented IT-silos lacking a Single Point of Truth across departments).

Following a five-step **Design Science** methodology (Johannesson & Perjons, 2021), we bridge this gap by:
1. Formalizing the workflow as a **BPMN 2.0** model calibrated with domain-expert durations, resource pools, costs, and gateway probabilities.
2. Simulating **1,000 synthetic process executions** directly into an **Object-Centric Event Log (OCEL 2.0)** that explicitly links events to shared boundary resources/data objects (`Förderbescheid`, `Projektantrag`, `Stellenprofil`, `Bewerbung`, `Vertrag`).
3. Constructing a **heterogeneous process graph** (`event`, `object` nodes; `follows`, `reads`, `writes` edges) and training a self-supervised **Heterogeneous Graph Attention Autoencoder (`HeteroGATAutoencoder`)** on link prediction.
4. Aggregating edge reconstruction errors (`1 - p` on valid transitions) to surface **structural bottlenecks, rework loops, and parallelization opportunities**, then validating findings against an independent domain-expert audit.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["BPMN 2.0 Model<br/>(HM Onboarding · 5 Lanes,<br/>4 XOR + 3 AND Gateways)"] --> B["Discrete-Event Simulator<br/>(1,000 Cases · Durations,<br/>EUR Costs, Probabilities)"]
    B --> C["OCEL 2.0 Log<br/>(~15k–17k Events · 5 Object<br/>Types · Boundary Resources)"]
    C --> D["Feature Engineering<br/>(6 Temporal/Cost Features +<br/>Activity/Resource/Gateway Vocab)"]
    D --> E["Heterogeneous Graph<br/>(Event-[follows]->Event,<br/>Event-[reads/writes]->Object)"]
    E --> F["HeteroGATAutoencoder<br/>(Link Prediction &<br/>Reconstruction Error)"]
    F --> G["Activity & Case<br/>Anomaly Ranking<br/>(Bottlenecks & Parallelization)"]
```

---

## Key Empirical Findings (HM Employee Onboarding Case Study)

### 1. Aggregated Process Graph & Anomaly Concentration (Paper Table 2 / Appendix 10.5)

Simulating **1,000 cases** of the *as-is* HM Employee Onboarding process (21 unique activities, 5 resources, 5 object types) and scoring edge reconstruction errors with the GAT autoencoder concentrated anomalies on **five structurally high-impact activities** (paper validation metrics: **ROC-AUC = `0.8696`**, exceeding the `≥ 0.60` success criterion; **F1 = `0.9930`**):

![HM Employee Onboarding Aggregated Process Anomaly Graph](assets/process_anomaly_graph.png)

| Rank | Activity (BPMN Task) | Avg. Anomaly Score | Median | Max | Instances Scored | Domain-Validated Structural Root Cause |
|---:|---|---:|---:|---:|---:|---|
| **1** | `Bewerber benachrichtigen` | **`0.010219`** | `0.010179` | `0.028375` | `1,000` | **Path divergence / parallelization signal:** convergence hub between fast direct hires (70%) and the long recruitment branch (30%). |
| **2** | `Ausschreibung erstellen` | **`0.009665`** | `0.004803` | `0.069291` | `296` | **Sequential time sink (15d fixed):** executed linearly after `Konto anlegen` (30d) instead of in parallel. |
| **3** | `Vertrag erstellen` | **`0.007059`** | `0.010079` | `0.034977` | `1,172` | **Rework loop & missing SPOT:** 10% contract rejection loop (`Vertrag ok?`) amplified by fragmented HR/applicant hand-offs. |
| **4** | `externe Ausschreibung` | **`0.006849`** | `0.004360` | `0.036747` | `115` | **Rare high-latency bottleneck:** triggered when internal posting yields no candidates (30% of recruited cases), adding 5d+ wait time. |
| **5** | `Stelle ausschreiben` | **`0.005931`** | `0.004754` | `0.024197` | `364` | **Long duration + rejection loop (29–31d):** repeated on 20% of non-direct hires when `Bewerber ok?` fails. |

---

### 2. Follow-Up Redesign Experiment: As-Is vs. Parallelized BPMN

To verify whether the GAT's top anomalies respond causally to process optimization, a follow-up experiment simulated a **parallelized BPMN redesign** (introducing parallel gateways for funding/account setup, job posting, and onboarding sign-off). As shown below, structural anomaly scores on **`Bewerber benachrichtigen` (`-92%`)**, **`Vertrag erstellen` (`-85%`)**, and **`Ausschreibung erstellen` (`-59%`)** dropped sharply—leaving `externe Ausschreibung` (`0.0117`) as the dominant residual bottleneck:

![As-Is vs Parallelized GAT Anomaly Ranking](assets/activity_anomaly_ranking.png)

Operational diagnostics across 1,000 simulated cases confirm why: parallelizing non-dependent tasks cuts median end-to-end lead time from **41.0 days → 10.9 days**, while cumulative duration analysis pinpoints `Konto anlegen` (`30,000` cumulative days), `Stelle ausschreiben` (`10,683 d`), and `Vertrag erstellen` (`7,695 d`) as the primary time sinks:

![Synthetic OCEL 2.0 Operational Diagnostics](assets/simulation_bottlenecks.png)

---

### 3. Synergy Between Domain Analysis and GNN Evaluation

| Inefficiency Category | Manual Domain Audit | GNN Structural Analysis | Combined Insight |
|---|---|---|---|
| **Insufficient Parallelization** | Hypothesized sequential drag between `Konto anlegen` & `Ausschreibung erstellen` | Flagged `Bewerber benachrichtigen` (`#1`) and `Ausschreibung erstellen` (`#2`) | Quantified branch divergence and validated parallelization priority |
| **Excessive Waiting Times** | Suspected external recruiting delays | Flagged `externe Ausschreibung` (`#4` as-is, `#1` post-redesign) | Isolated genuine idle-time bottleneck |
| **Rework & Handoffs** | Noted lack of unified contract platform | Flagged `Vertrag erstellen` (`#3`, 1,172 instances / 1,000 cases) | Quantified rework loop impact |
| **Missing SPOT / IT-Silos** | Identified redundant `Förderbescheid senden` & missing shared data store | *Outside pure flow topology* | Confirmed domain expertise remains essential for IT-landscape root causes |

---

## Modeling & Implementation Details

- **Declarative BPMN 2.0 → OCEL 2.0 Simulation ([`simulator.py`](src/ocel_gnn/simulator.py)):** Discrete-event simulation engine configured via [`configs/hm_onboarding.yaml`](configs/hm_onboarding.yaml) for both the `as_is` and `parallel` HM Onboarding process variants, plus a standard-library BPMN 2.0 XML parser for external process models.
- **Temporal Features & Case-Level Partitioning ([`features.py`](src/ocel_gnn/features.py), [`graph_builder.py`](src/ocel_gnn/graph_builder.py)):** Extracts per-case temporal deltas (`time_since_last_event_in_case`, `time_since_case_start`), activity durations, EUR resource costs, and activity/resource/gateway encodings. Splits data strictly at the **case level** (`70/15/15` train/val/test), fits min-max scaling on training cases only, and excludes supervision edges from `msg_edge_index_dict` during message passing.
- **Directed Edge Reconstruction & Hard Negative Sampling ([`models.py`](src/ocel_gnn/models.py), [`train.py`](src/ocel_gnn/train.py)):** `HeteroGATAutoencoder` stacks heterogeneous `GATConv` layers with `LayerNorm` and `Dropout` over `event` and `object` nodes (`follows`, `reads`, `writes`) and scores candidate transitions with a **directed MLP edge decoder** `MLP([z_src ‖ z_tgt ‖ z_src ⊙ z_tgt])` (with `decoder_type: "dot"` available for baseline comparison). Training samples balanced 1:1 intra-case negative pairs including reverse chronological pairs `(v, u)`.

---

## Quickstart

### 1. Install
```bash
# Core install (simulator, feature engineering, graph diagnostics, figures & tests — no GPU needed)
pip install -e ".[dev]"

# Full install (adds PyTorch, PyTorch Geometric & scikit-learn for HeteroGAT training)
pip install -e ".[train,dev]"
```

### 2. Simulate OCEL 2.0 Event Logs & Reproduce Figures (Instant)
```bash
# Simulate 1,000 cases of the HM Onboarding process into OCEL 2.0 JSON
python scripts/simulate_ocel.py --variant as_is --num-cases 1000 --output outputs/hm_as_is.json

# Validate end-to-end simulation, case-level splitting & feature shapes (no GPU required)
python scripts/run_pipeline.py --simulate-only --variant as_is

# Regenerate all 3 publication figures in assets/
python scripts/generate_figures.py
```

### 3. Train the HeteroGAT Autoencoder (Requires `.[train]`)
```bash
# Inspect declarative config before training
python scripts/run_pipeline.py --dry-run

# Run full simulate -> HeteroData -> HeteroGATAutoencoder -> anomaly scoring
python scripts/run_pipeline.py --config configs/gat_default.yaml --variant as_is --output-dir outputs/as_is_run
```

### 4. Run Automated Tests
```bash
pytest
```

---

## Repository Structure

```text
.
├── configs/
│   ├── hm_onboarding.yaml        # Formalized HM Onboarding process (as_is & parallel variants)
│   └── gat_default.yaml          # HeteroGATAutoencoder & training hyperparameters
├── src/ocel_gnn/                 # Modular simulation, graph ML & anomaly detection package
│   ├── simulator.py              # Standalone YAML/BPMN 2.0 -> OCEL 2.0 discrete-event simulator
│   ├── features.py               # Temporal feature extraction, train-only scaling, balanced intra-case negatives
│   ├── graph_builder.py          # PyG HeteroData construction & case-level link splits
│   ├── models.py                 # HeteroGATAutoencoder (directed MLP / dot) + GAT/GCN baselines
│   ├── train.py                  # Seeded training loop with early stopping & CLI runner
│   ├── anomaly.py                # TP/FP reconstruction-error scoring, activity/case aggregation, LOF
│   └── plotting.py               # Publication-grade process graph & operational bottleneck plots
├── scripts/                      # Thin CLI entrypoints (simulate_ocel, run_pipeline, generate_figures)
├── notebooks/
│   └── demo_ocel_gnn.ipynb       # Clean, self-contained end-to-end walkthrough notebook
├── results/
│   ├── paper_activity_anomalies.csv    # Published Appendix 10.5 activity anomaly table
│   ├── paper_fp_edges.csv              # Published Appendix 10.4 FP edge predictions
│   └── parallel_activity_anomalies.csv # Parallelized BPMN redesign anomaly scores
├── assets/                       # 300-DPI publication figures embedded above
├── tests/                        # Fast pytest suite covering simulation, graph splits, plotting & CLI
└── pyproject.toml                # PEP 621 packaging & console scripts
```

---

## Academic Attribution

Based on the module research paper:

> L. Pöckl, E. Büchele, M.-M. Lebherz, **A. Katzorke**, and E. Y. W. Peng, *"Digitalization with GNNs: Structural Anomaly Detection on BPMN Process Models via Synthetic Object-Centric Event Logs,"* University of Applied Sciences Munich (Hochschule München), supervised by Prof. Dr.-Ing. Rainer Schmidt, June 2025.
