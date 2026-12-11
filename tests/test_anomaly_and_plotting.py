import numpy as np
import pytest

from ocel_gnn.anomaly import (
    aggregate_activity_anomalies,
    aggregate_case_anomalies,
    score_edges_from_probs,
)
from ocel_gnn.plotting import generate_all_figures
from ocel_gnn.simulator import get_project_root


def test_anomaly_scoring_and_aggregation():
    events = [
        {"case_id": "C1", "activity_bpmn_id": "Act_A", "activity": "A"},
        {"case_id": "C1", "activity_bpmn_id": "Act_B", "activity": "B"},
        {"case_id": "C1", "activity_bpmn_id": "Act_C", "activity": "C"},
    ]
    edge_index = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64)
    labels = np.array([1, 1, 0], dtype=np.int64)
    probs = np.array([0.90, 0.40, 0.80], dtype=np.float32)

    edge_df = score_edges_from_probs(edge_index, labels, probs, events)
    assert list(edge_df["anomaly_type"]) == ["TP", "TP", "FP"]
    assert edge_df["reconstruction_error"].tolist() == pytest.approx([0.10, 0.60, 0.80], abs=1e-5)

    act_df = aggregate_activity_anomalies(edge_df)
    # Act_B and Act_C touch the 0.60 TP error edge; Act_A only touches 0.10
    assert act_df.iloc[-1]["activity_bpmn_id"] == "Act_A"
    assert act_df.iloc[-1]["avg_anomaly_score"] == pytest.approx(0.10, abs=1e-5)

    case_df = aggregate_case_anomalies(edge_df)
    assert len(case_df) == 1
    assert case_df.iloc[0]["mean_case_anomaly"] == pytest.approx(0.35, abs=1e-5)


def test_generate_all_figures_end_to_end(tmp_path):
    root = get_project_root()
    paths = generate_all_figures(
        process_config=root / "configs" / "hm_onboarding.yaml",
        results_dir=root / "results",
        out_dir=tmp_path,
        num_cases=150,
        seed=42,
    )
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 20_000
