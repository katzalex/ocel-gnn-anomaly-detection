"""
anomaly.py — Reconstruction-error anomaly scoring (TP & FP edges),
activity-level and case-level aggregation, and optional embedding diagnostics
(LOF / DBSCAN / t-SNE).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd


def score_edges_from_probs(
    edge_index: np.ndarray,
    true_labels: np.ndarray,
    predicted_probs: np.ndarray,
    events: Sequence[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Build a per-edge anomaly table separating:
      - **TP anomalies** (``true_label == 1``): valid chronological transitions
        with high reconstruction error ``1 - p`` (structurally improbable valid
        edges indicating bottlenecks, skips, or rare branches).
      - **FP anomalies** (``true_label == 0``): invalid transitions predicted
        as probable (reconstruction error ``p``).
    """
    rows = []
    for k in range(edge_index.shape[1]):
        u = int(edge_index[0, k])
        v = int(edge_index[1, k])
        y = int(true_labels[k])
        p = float(predicted_probs[k])
        err = (1.0 - p) if y == 1 else p

        ev_u = events[u]
        ev_v = events[v]
        rows.append(
            {
                "src_idx": u,
                "tgt_idx": v,
                "case_id": ev_u["case_id"],
                "src_activity_id": ev_u["activity_bpmn_id"],
                "src_activity": ev_u["activity"],
                "tgt_activity_id": ev_v["activity_bpmn_id"],
                "tgt_activity": ev_v["activity"],
                "true_label": y,
                "anomaly_type": "TP" if y == 1 else "FP",
                "predicted_prob": p,
                "reconstruction_error": err,
            }
        )
    return pd.DataFrame(rows)


def aggregate_activity_anomalies(edge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate TP reconstruction errors to per-event-instance max error and then
    compute activity-level mean, median, max, min, and scored instance counts
    (matching Table 2 and Appendix 10.5 of the HM Module Paper).
    """
    tp_df = edge_df[edge_df["true_label"] == 1].copy()
    if tp_df.empty:
        return pd.DataFrame(
            columns=[
                "activity_bpmn_id",
                "activity_name",
                "avg_anomaly_score",
                "median_anomaly_score",
                "max_anomaly_score",
                "min_anomaly_score",
                "instances_scored",
            ]
        )

    # Every event node participates as source and/or target of valid follows edges
    src_part = tp_df[["src_idx", "src_activity_id", "src_activity", "reconstruction_error"]].rename(
        columns={
            "src_idx": "event_idx",
            "src_activity_id": "activity_bpmn_id",
            "src_activity": "activity_name",
        }
    )
    tgt_part = tp_df[["tgt_idx", "tgt_activity_id", "tgt_activity", "reconstruction_error"]].rename(
        columns={
            "tgt_idx": "event_idx",
            "tgt_activity_id": "activity_bpmn_id",
            "tgt_activity": "activity_name",
        }
    )
    incident = pd.concat([src_part, tgt_part], ignore_index=True)

    per_instance = (
        incident.groupby(["event_idx", "activity_bpmn_id", "activity_name"], as_index=False)[
            "reconstruction_error"
        ]
        .max()
        .rename(columns={"reconstruction_error": "instance_max_error"})
    )

    stats = (
        per_instance.groupby(["activity_bpmn_id", "activity_name"], as_index=False)
        .agg(
            avg_anomaly_score=("instance_max_error", "mean"),
            median_anomaly_score=("instance_max_error", "median"),
            max_anomaly_score=("instance_max_error", "max"),
            min_anomaly_score=("instance_max_error", "min"),
            instances_scored=("event_idx", "count"),
        )
        .sort_values("avg_anomaly_score", ascending=False)
        .reset_index(drop=True)
    )
    return stats


def aggregate_case_anomalies(edge_df: pd.DataFrame) -> pd.DataFrame:
    """Compute case-level mean and max TP reconstruction error across cases."""
    tp_df = edge_df[edge_df["true_label"] == 1]
    if tp_df.empty:
        return pd.DataFrame(columns=["case_id", "mean_case_anomaly", "max_case_anomaly", "num_edges"])
    return (
        tp_df.groupby("case_id", as_index=False)
        .agg(
            mean_case_anomaly=("reconstruction_error", "mean"),
            max_case_anomaly=("reconstruction_error", "max"),
            num_edges=("reconstruction_error", "count"),
        )
        .sort_values("mean_case_anomaly", ascending=False)
        .reset_index(drop=True)
    )


def compute_embedding_lof_scores(embeddings: np.ndarray, n_neighbors: int = 20) -> np.ndarray:
    """Optional Local Outlier Factor (LOF) anomaly scoring on learned node embeddings."""
    from sklearn.neighbors import LocalOutlierFactor

    k = min(n_neighbors, max(1, len(embeddings) - 1))
    lof = LocalOutlierFactor(n_neighbors=k)
    lof.fit_predict(embeddings)
    return -lof.negative_outlier_factor_
