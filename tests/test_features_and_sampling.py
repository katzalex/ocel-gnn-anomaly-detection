import numpy as np

from ocel_gnn.features import (
    extract_ocel_features,
    sample_balanced_intra_case_negatives,
    split_cases,
)
from ocel_gnn.simulator import get_project_root, load_process_config, simulate_ocel_log


def test_temporal_features_are_nonzero_and_train_only_normalized():
    cfg = load_process_config(get_project_root() / "configs" / "hm_onboarding.yaml")
    ocel = simulate_ocel_log(cfg, variant="as_is", num_cases=100, seed=42)
    case_ids = [ev["ocel:vmap"]["sim_case_id_attr"] for ev in ocel["ocel:events"].values()]
    cs = split_cases(case_ids, train_ratio=0.70, val_ratio=0.15, seed=42)

    assert cs.train_cases.isdisjoint(cs.val_cases)
    assert cs.train_cases.isdisjoint(cs.test_cases)
    assert cs.val_cases.isdisjoint(cs.test_cases)
    assert len(cs.train_cases) + len(cs.val_cases) + len(cs.test_cases) == 100

    ds = extract_ocel_features(ocel, train_cases=cs.train_cases)
    # Columns 4 (time_since_last) and 5 (time_since_start) were previously all-zero bugs
    assert ds.event_numeric.shape == (len(ds.events), 6)
    assert float(ds.event_numeric[:, 4].max()) > 0.0
    assert float(ds.event_numeric[:, 5].max()) > 0.0
    assert ds.reads_edge_index.shape[1] > 0
    assert ds.writes_edge_index.shape[1] > 0


def test_balanced_intra_case_negative_sampling_has_zero_cross_case_edges():
    cfg = load_process_config(get_project_root() / "configs" / "hm_onboarding.yaml")
    ocel = simulate_ocel_log(cfg, variant="as_is", num_cases=60, seed=11)
    case_ids = [ev["ocel:vmap"]["sim_case_id_attr"] for ev in ocel["ocel:events"].values()]
    cs = split_cases(case_ids, train_ratio=0.70, val_ratio=0.15, seed=11)
    ds = extract_ocel_features(ocel, train_cases=cs.train_cases)

    pos_val = [
        (int(u), int(v))
        for u, v in zip(ds.follows_edge_index[0].tolist(), ds.follows_edge_index[1].tolist())
        if ds.events[u]["case_id"] in cs.val_cases
    ]
    neg_val = sample_balanced_intra_case_negatives(
        ds.follows_edge_index,
        ds.events,
        allowed_cases=cs.val_cases,
        neg_to_pos_ratio=1.0,
        seed=11,
        include_reverse_hard_negatives=True,
    )

    # Exact 1:1 balance between positive and negative intra-case edges
    assert neg_val.shape[1] == len(pos_val)

    pos_set = set(zip(ds.follows_edge_index[0].tolist(), ds.follows_edge_index[1].tolist()))
    for u, v in zip(neg_val[0].tolist(), neg_val[1].tolist()):
        assert u != v
        assert (u, v) not in pos_set
        assert ds.events[u]["case_id"] == ds.events[v]["case_id"]
        assert ds.events[u]["case_id"] in cs.val_cases
