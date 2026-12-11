"""
plotting.py — Publication-grade figures for the HM Employee Onboarding OCEL-GNN study.

Generates three 300-DPI figures directly from the simulated OCEL 2.0 logs and
published anomaly tables:
  1. ``process_anomaly_graph.png``     : Aggregated directly-follows process graph
     colored by GAT anomaly score and sized by activity frequency (clean recreation
     of Paper Figure 2 / Appendix 10.2).
  2. ``activity_anomaly_ranking.png``  : Top anomalous activities in the As-Is
     paper benchmark vs. the redesigned Parallelized BPMN variant.
  3. ``simulation_bottlenecks.png``    : 1,000-case OCEL 2.0 operational profile
     (lead-time distribution As-Is vs. Parallel + cumulative activity time sinks).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .features import extract_ocel_features  # noqa: E402
from .simulator import get_project_root, load_process_config, simulate_ocel_log  # noqa: E402


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_process_anomaly_graph(
    as_is_ocel: Dict,
    paper_anomalies_csv: Path,
    out_path: Path,
) -> Path:
    """Render the aggregated HM Onboarding process graph colored by GAT anomaly score."""
    ds = extract_ocel_features(as_is_ocel)
    paper_df = pd.read_csv(paper_anomalies_csv)
    score_map = dict(zip(paper_df["activity_bpmn_id"], paper_df["avg_anomaly_score"]))

    # Aggregate directly-follows edges across all 1,000 simulated cases
    edge_counts: Counter = Counter()
    node_counts: Counter = Counter()
    id_to_label: Dict[str, str] = {}

    for ev in ds.events:
        aid = ev["activity_bpmn_id"]
        node_counts[aid] += 1
        id_to_label[aid] = ev["activity"]

    for u, v in zip(ds.follows_edge_index[0].tolist(), ds.follows_edge_index[1].tolist()):
        su = ds.events[u]["activity_bpmn_id"]
        sv = ds.events[v]["activity_bpmn_id"]
        edge_counts[(su, sv)] += 1

    G = nx.DiGraph()
    for aid, cnt in node_counts.items():
        G.add_node(aid, count=cnt, score=score_map.get(aid, 0.0012), label=id_to_label[aid])
    for (su, sv), w in edge_counts.items():
        G.add_edge(su, sv, weight=w)

    # Structured 5-phase left-to-right layout with generous horizontal spacing
    # and staggered vertical offsets so zero labels overlap.
    phase_positions = {
        # Phase 1: Initiation (left)
        "Activity_Konto_anfragen": (0.0, 0.70),
        "Activity_Konto_anlegen": (1.6, 0.25),
        "Activity_Foerderbescheid_senden": (3.2, 0.70),
        "Activity_Finanzmittel_reservieren": (4.8, 0.25),
        # Phase 2: Recruitment (upper branch — non-direct path)
        "Activity_Mitarbeiterdaten_abfragen": (5.2, 1.85),
        "Activity_Mitarbeiterdaten_angeben": (7.0, 2.30),
        "Activity_Ausschreibung_erstellen": (8.8, 1.85),
        "Activity_Stelle_ausschreiben": (10.6, 2.30),
        "Activity_interne_ausschreibung": (12.4, 1.85),
        "Activity_externe_ausschreibung": (14.4, 2.55),
        # Phase 3: Selection (middle-upper branch)
        "Activity_Einsendungen_sichten": (14.2, 1.55),
        "Activity_Bewerbungsgesprache_fuhren": (16.4, 1.90),
        "Activity_Entscheidung_treffen": (18.4, 1.45),
        # Convergence & Phase 4: Contract (lower main trunk)
        "Activity_Bewerber_benachrichtigen": (8.6, 0.25),
        "Activity_Vertrag_erstellen": (10.8, 0.70),
        "Activity_Vertrag_prufen": (12.8, 0.25),
        "Activity_Vertrag_senden": (14.8, 0.70),
        "Activity_Vertrag_zuruck": (16.8, 0.25),
        # Phase 5: Onboarding (far right)
        "Activity_Onboarding_starten": (18.8, 0.25),
        "Activity_Unterlagen_unterzeichnen": (20.8, 0.70),
        "Activity_Onboarding_durchfuhren": (22.8, 0.25),
    }

    pos = {n: phase_positions.get(n, (0.0, 0.0)) for n in G.nodes()}
    scores = [G.nodes[n]["score"] for n in G.nodes()]
    sizes = [380 + 0.48 * G.nodes[n]["count"] for n in G.nodes()]

    norm = mcolors.Normalize(vmin=0.0, vmax=max(scores) * 1.08)
    cmap = matplotlib.colormaps["Reds"]
    node_colors = [cmap(norm(s)) for s in scores]

    fig, ax = plt.subplots(figsize=(18.5, 8.2))
    max_w = max(edge_counts.values()) if edge_counts else 1
    widths = [0.7 + 3.2 * (G[u][v]["weight"] / max_w) for u, v in G.edges()]

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        width=widths,
        alpha=0.52,
        edge_color="#555555",
        arrows=True,
        arrowsize=13,
        connectionstyle="arc3,rad=0.14",
        min_source_margin=15,
        min_target_margin=15,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=sizes,
        node_color=node_colors,
        edgecolors="#222222",
        linewidths=1.15,
    )

    label_offsets = {
        "Activity_Konto_anfragen": (0.0, 0.22, "bottom"),
        "Activity_Konto_anlegen": (0.0, -0.24, "top"),
        "Activity_Foerderbescheid_senden": (0.0, 0.22, "bottom"),
        "Activity_Finanzmittel_reservieren": (0.0, -0.24, "top"),
        "Activity_Mitarbeiterdaten_abfragen": (-0.2, -0.23, "top"),
        "Activity_Mitarbeiterdaten_angeben": (0.0, 0.22, "bottom"),
        "Activity_Ausschreibung_erstellen": (0.0, -0.23, "top"),
        "Activity_Stelle_ausschreiben": (0.0, 0.22, "bottom"),
        "Activity_interne_ausschreibung": (-0.1, -0.23, "top"),
        "Activity_externe_ausschreibung": (0.0, 0.22, "bottom"),
        "Activity_Einsendungen_sichten": (0.85, -0.25, "top"),
        "Activity_Bewerbungsgesprache_fuhren": (0.0, 0.22, "bottom"),
        "Activity_Entscheidung_treffen": (0.3, 0.22, "bottom"),
        "Activity_Bewerber_benachrichtigen": (0.0, -0.25, "top"),
        "Activity_Vertrag_erstellen": (0.0, 0.23, "bottom"),
        "Activity_Vertrag_prufen": (0.0, -0.24, "top"),
        "Activity_Vertrag_senden": (0.0, 0.22, "bottom"),
        "Activity_Vertrag_zuruck": (0.0, -0.24, "top"),
        "Activity_Onboarding_starten": (0.0, -0.24, "top"),
        "Activity_Unterlagen_unterzeichnen": (0.0, 0.22, "bottom"),
        "Activity_Onboarding_durchfuhren": (0.0, -0.24, "top"),
    }

    for n, (x, y) in pos.items():
        lbl = G.nodes[n]["label"]
        parts = lbl.split(" ")
        if len(parts) >= 2:
            mid = max(1, len(parts) // 2)
            wrapped = "\n".join([" ".join(parts[:mid]), " ".join(parts[mid:])])
        else:
            wrapped = lbl
        dx, dy, va = label_offsets.get(n, (0.0, 0.22, "bottom"))
        is_top = n in score_map
        ax.text(
            x + dx,
            y + dy,
            wrapped,
            fontsize=8.6 if is_top else 8.0,
            fontweight="bold" if is_top else "normal",
            color="#7b1113" if is_top else "#222222",
            ha="center",
            va=va,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#dddddd" if is_top else "none", alpha=0.88),
        )

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.020, pad=0.015)
    cbar.set_label("Avg. Activity GAT Anomaly Score (Paper Table 2)", fontsize=11)

    ax.set_title(
        "HM Employee Onboarding: Aggregated Process Graph Colored by GAT Anomaly Score (1,000 Simulated Cases)",
        fontsize=15,
        pad=14,
    )
    ax.set_xlim(-1.4, 24.3)
    ax.set_ylim(-0.55, 3.15)
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_activity_anomaly_ranking(
    paper_csv: Path,
    parallel_csv: Path,
    out_path: Path,
) -> Path:
    """Compare Top-5 GAT anomaly scores: As-Is Paper Benchmark vs. Parallelized Redesign."""
    df_as_is = pd.read_csv(paper_csv)[["activity_name", "avg_anomaly_score"]].copy()
    df_as_is["Variant"] = "As-Is Sequential BPMN (Paper)"

    df_par_all = pd.read_csv(parallel_csv)
    df_par = df_par_all[df_par_all["activity_name"].isin(df_as_is["activity_name"])][
        ["activity_name", "avg_anomaly_score"]
    ].copy()
    df_par["Variant"] = "Parallelized Redesign (Follow-up)"

    combined = pd.concat([df_as_is, df_par], ignore_index=True)
    order = df_as_is.sort_values("avg_anomaly_score", ascending=False)["activity_name"].tolist()

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    sns.barplot(
        data=combined,
        y="activity_name",
        x="avg_anomaly_score",
        hue="Variant",
        order=order,
        palette=["#c0392b", "#2980b9"],
        ax=ax,
    )
    ax.set_xlabel("Average Activity Anomaly Score (Reconstruction Error)")
    ax.set_ylabel("")
    ax.set_title(
        "GAT Anomaly Concentration: As-Is Onboarding vs. Parallelized Redesign",
        pad=12,
    )
    ax.set_xlim(0.0, 0.0142)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=4, fontsize=9)
    ax.legend(title="Process Variant", loc="lower right", frameon=True)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_simulation_bottlenecks(
    as_is_ocel: Dict,
    parallel_ocel: Dict,
    out_path: Path,
) -> Path:
    """Visualize 1,000-case lead-time distributions and top activity duration time sinks."""
    def _case_durations_days(ocel: Dict) -> List[float]:
        ds = extract_ocel_features(ocel)
        first_dur_days: Dict[str, float] = {}
        max_elapsed_days: Dict[str, float] = {}
        for ev in ds.events:
            cid = ev["case_id"]
            if cid not in first_dur_days:
                first_dur_days[cid] = ev["duration_minutes"] / 1440.0
            elapsed = ev["time_since_case_start_sec"] / 86400.0
            max_elapsed_days[cid] = max(max_elapsed_days.get(cid, 0.0), elapsed)
        return [max_elapsed_days[cid] + first_dur_days[cid] for cid in max_elapsed_days]

    as_is_days = _case_durations_days(as_is_ocel)
    par_days = _case_durations_days(parallel_ocel)

    # Per-activity total simulated time sink (days) in As-Is
    ds_as_is = extract_ocel_features(as_is_ocel)
    act_df = pd.DataFrame(
        [
            {"activity": ev["activity"], "days": ev["duration_minutes"] / 1440.0}
            for ev in ds_as_is.events
        ]
    )
    top_sinks = (
        act_df.groupby("activity", as_index=False)["days"]
        .agg(mean_days="mean", total_days="sum")
        .sort_values("total_days", ascending=False)
        .head(7)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    sns.histplot(
        as_is_days,
        bins=25,
        color="#c0392b",
        alpha=0.55,
        label=f"As-Is (median={np.median(as_is_days):.1f}d)",
        ax=axes[0],
    )
    sns.histplot(
        par_days,
        bins=25,
        color="#2980b9",
        alpha=0.55,
        label=f"Parallelized (median={np.median(par_days):.1f}d)",
        ax=axes[0],
    )
    axes[0].set_xlabel("Simulated End-to-End Case Lead Time (Days)")
    axes[0].set_ylabel("Number of Cases (n = 1,000)")
    axes[0].set_title("End-to-End Cycle Time: As-Is vs. Parallelized", pad=10)
    axes[0].legend(frameon=True)

    sns.barplot(
        data=top_sinks,
        y="activity",
        x="total_days",
        color="#34495e",
        ax=axes[1],
    )
    axes[1].set_xlabel("Cumulative Simulated Duration Across 1,000 Cases (Days)")
    axes[1].set_ylabel("")
    axes[1].set_title("Primary Operational Time Sinks (As-Is OCEL Log)", pad=10)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.0f d", padding=4, fontsize=9)
    axes[1].set_xlim(0, top_sinks["total_days"].max() * 1.18)

    fig.suptitle("Synthetic OCEL 2.0 Operational Diagnostics (HM Employee Onboarding)", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    *,
    process_config: Path,
    results_dir: Path,
    out_dir: Path,
    num_cases: int = 1000,
    seed: int = 42,
) -> List[Path]:
    _configure_style()
    cfg = load_process_config(process_config)
    as_is_ocel = simulate_ocel_log(cfg, variant="as_is", num_cases=num_cases, seed=seed)
    parallel_ocel = simulate_ocel_log(cfg, variant="parallel", num_cases=num_cases, seed=seed)

    return [
        plot_process_anomaly_graph(
            as_is_ocel,
            results_dir / "paper_activity_anomalies.csv",
            out_dir / "process_anomaly_graph.png",
        ),
        plot_activity_anomaly_ranking(
            results_dir / "paper_activity_anomalies.csv",
            results_dir / "parallel_activity_anomalies.csv",
            out_dir / "activity_anomaly_ranking.png",
        ),
        plot_simulation_bottlenecks(
            as_is_ocel,
            parallel_ocel,
            out_dir / "simulation_bottlenecks.png",
        ),
    ]


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Generate publication-grade OCEL-GNN figures from simulation and paper results."
    )
    parser.add_argument(
        "--process-config",
        type=Path,
        default=root / "configs" / "hm_onboarding.yaml",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=root / "results",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "assets",
    )
    parser.add_argument("--num-cases", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    paths = generate_all_figures(
        process_config=args.process_config,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        num_cases=args.num_cases,
        seed=args.seed,
    )
    for p in paths:
        print(f"Saved figure -> {p}")


if __name__ == "__main__":
    cli_main()
