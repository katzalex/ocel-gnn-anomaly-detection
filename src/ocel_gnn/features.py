"""
features.py — OCEL 2.0 feature extraction, case-level splitting, train-only
normalization, and exact balanced intra-case negative sampling.

Design guarantees:
  1. Computes exact per-case ``time_since_last_event_sec`` and
     ``time_since_case_start_sec`` deltas alongside activity durations and costs.
  2. Fits numeric normalization strictly on training cases to prevent validation
     and test distribution leakage.
  3. Samples negative ``(event)-[:follows]->(event)`` edges directly within each
     case at a balanced 1:1 ratio, including reverse chronological hard negatives.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass
class CaseSplit:
    train_cases: Set[str]
    val_cases: Set[str]
    test_cases: Set[str]


@dataclass
class OcelFeatureDataset:
    events: List[Dict[str, Any]]
    event_numeric: np.ndarray  # shape: (N_events, 6)
    event_activity_idx: np.ndarray
    event_resource_idx: np.ndarray
    event_gateway_idx: np.ndarray
    event_chosen_target_idx: np.ndarray
    object_ids: List[str]
    object_type_idx: np.ndarray
    # Directed edge index arrays (2, E)
    follows_edge_index: np.ndarray
    follows_edge_cases: List[str]
    reads_edge_index: np.ndarray
    writes_edge_index: np.ndarray
    # Vocabularies
    activity_to_idx: Dict[str, int]
    resource_to_idx: Dict[str, int]
    gateway_to_idx: Dict[str, int]
    chosen_target_to_idx: Dict[str, int]
    object_type_to_idx: Dict[str, int]
    norm_scales: Dict[str, float]


def split_cases(
    case_ids: Sequence[str],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> CaseSplit:
    """Partition unique case IDs deterministically into disjoint train/val/test sets."""
    unique_cases = sorted(set(case_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_cases))
    shuffled = [unique_cases[i] for i in perm]

    n = len(shuffled)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_val = max(1, n - n_train - 1)

    train = set(shuffled[:n_train])
    val = set(shuffled[n_train : n_train + n_val])
    test = set(shuffled[n_train + n_val :])
    return CaseSplit(train_cases=train, val_cases=val, test_cases=test)


def extract_ocel_features(
    ocel: Dict[str, Any],
    *,
    train_cases: Optional[Set[str]] = None,
) -> OcelFeatureDataset:
    """
    Parse an OCEL 2.0 dict into sorted event records, normalized numeric
    features (fitted on ``train_cases`` if provided), integer vocab indices,
    and directed edge lists for ``follows``, ``reads``, and ``writes``.
    """
    ocel_events = ocel.get("ocel:events", {})
    ocel_objects = ocel.get("ocel:objects", {})

    parsed: List[Dict[str, Any]] = []
    for event_id, ev in ocel_events.items():
        vmap = ev.get("ocel:vmap", {})
        parsed.append(
            {
                "event_id": event_id,
                "activity": ev.get("ocel:activity", "UNKNOWN"),
                "timestamp": datetime.fromisoformat(ev["ocel:timestamp"]),
                "omap": list(ev.get("ocel:omap", [])),
                "omap_qualifiers": dict(ev.get("ocel:omap_qualifiers", {})),
                "case_id": str(vmap.get("sim_case_id_attr", "UNKNOWN_CASE")),
                "step_attr": vmap.get("step_attr"),
                "duration_minutes": float(vmap.get("activity_duration_minutes_attr", 0.0) or 0.0),
                "cost": float(vmap.get("cost_attr", 0.0) or 0.0),
                "resource": str(vmap.get("resource_attr", "DefaultResource") or "DefaultResource"),
                "activity_bpmn_id": str(
                    vmap.get("activity_id_attr", ev.get("ocel:activity", "UNKNOWN"))
                ),
                "gateway_id": vmap.get("gateway_id_attr"),
                "chosen_target": vmap.get("chosen_target_after_gateway_attr"),
            }
        )

    # Sort deterministically by (case_id, step_attr, timestamp, event_id)
    parsed.sort(
        key=lambda e: (
            e["case_id"],
            e["step_attr"] if e["step_attr"] is not None else 10**9,
            e["timestamp"],
            e["event_id"],
        )
    )

    # Compute per-case temporal deltas relative to case start and preceding event
    case_start_ts: Dict[str, datetime] = {}
    case_prev_ts: Dict[str, datetime] = {}
    for ev in parsed:
        cid = ev["case_id"]
        ts = ev["timestamp"]
        if cid not in case_start_ts:
            case_start_ts[cid] = ts
            ev["time_since_case_start_sec"] = 0.0
            ev["time_since_last_event_sec"] = 0.0
        else:
            ev["time_since_case_start_sec"] = max(0.0, (ts - case_start_ts[cid]).total_seconds())
            ev["time_since_last_event_sec"] = max(0.0, (ts - case_prev_ts[cid]).total_seconds())
        case_prev_ts[cid] = ts

    # Vocabularies
    activity_to_idx = {a: i for i, a in enumerate(sorted({e["activity"] for e in parsed}))}
    resource_to_idx = {r: i for i, r in enumerate(sorted({e["resource"] for e in parsed}))}
    gateway_to_idx = {
        g: i for i, g in enumerate(sorted({e["gateway_id"] for e in parsed if e["gateway_id"]}))
    }
    chosen_target_to_idx = {
        t: i
        for i, t in enumerate(sorted({e["chosen_target"] for e in parsed if e["chosen_target"]}))
    }

    object_ids = sorted(ocel_objects.keys())
    object_id_to_idx = {oid: i for i, oid in enumerate(object_ids)}
    object_type_to_idx = {
        ot: i
        for i, ot in enumerate(sorted({o.get("ocel:type", "UNKNOWN") for o in ocel_objects.values()}))
    }

    # Train-only normalization scales (prevents val/test leakage)
    fit_events = (
        [e for e in parsed if e["case_id"] in train_cases] if train_cases is not None else parsed
    )
    if not fit_events:
        fit_events = parsed

    norm_scales = {
        "max_duration": max((e["duration_minutes"] for e in fit_events), default=1.0) or 1.0,
        "max_cost": max((e["cost"] for e in fit_events), default=1.0) or 1.0,
        "max_since_last": max((e["time_since_last_event_sec"] for e in fit_events), default=1.0)
        or 1.0,
        "max_since_start": max((e["time_since_case_start_sec"] for e in fit_events), default=1.0)
        or 1.0,
    }

    numeric_rows = []
    act_idx, res_idx, gw_idx, tgt_idx = [], [], [], []
    for ev in parsed:
        numeric_rows.append(
            [
                ev["timestamp"].hour / 23.0,
                ev["timestamp"].weekday() / 6.0,
                ev["duration_minutes"] / norm_scales["max_duration"],
                ev["cost"] / norm_scales["max_cost"],
                ev["time_since_last_event_sec"] / norm_scales["max_since_last"],
                ev["time_since_case_start_sec"] / norm_scales["max_since_start"],
            ]
        )
        act_idx.append(activity_to_idx[ev["activity"]])
        res_idx.append(resource_to_idx[ev["resource"]])
        gw_idx.append(gateway_to_idx.get(ev["gateway_id"], -1))
        tgt_idx.append(chosen_target_to_idx.get(ev["chosen_target"], -1))

    event_numeric = (
        np.asarray(numeric_rows, dtype=np.float32)
        if numeric_rows
        else np.empty((0, 6), dtype=np.float32)
    )
    object_type_idx = np.asarray(
        [object_type_to_idx[ocel_objects[oid].get("ocel:type", "UNKNOWN")] for oid in object_ids],
        dtype=np.int64,
    )

    # Event -> Object edges separated by OCEL qualifier (reads vs. writes)
    reads_src, reads_dst = [], []
    writes_src, writes_dst = [], []
    for ev_i, ev in enumerate(parsed):
        quals = ev["omap_qualifiers"]
        for oid in ev["omap"]:
            if oid not in object_id_to_idx:
                continue
            obj_i = object_id_to_idx[oid]
            q = quals.get(oid, "writes")
            if q == "reads":
                reads_src.append(ev_i)
                reads_dst.append(obj_i)
            else:
                writes_src.append(ev_i)
                writes_dst.append(obj_i)

    # Event -> Event chronological follows edges using step_attr (handles parallel steps cleanly)
    follows_src, follows_dst = [], []
    follows_cases: List[str] = []
    events_by_case: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for ev_i, ev in enumerate(parsed):
        events_by_case[ev["case_id"]].append((ev_i, ev))

    for cid, case_evs in events_by_case.items():
        by_step: Dict[int, List[int]] = defaultdict(list)
        for fallback_s, (ev_i, ev) in enumerate(case_evs, start=1):
            s = int(ev["step_attr"]) if ev["step_attr"] is not None else fallback_s
            by_step[s].append(ev_i)
        sorted_steps = sorted(by_step.keys())
        for s_prev, s_next in zip(sorted_steps[:-1], sorted_steps[1:]):
            for u in by_step[s_prev]:
                for v in by_step[s_next]:
                    follows_src.append(u)
                    follows_dst.append(v)
                    follows_cases.append(cid)

    def _to_edge_array(src: List[int], dst: List[int]) -> np.ndarray:
        if not src:
            return np.empty((2, 0), dtype=np.int64)
        return np.asarray([src, dst], dtype=np.int64)

    return OcelFeatureDataset(
        events=parsed,
        event_numeric=event_numeric,
        event_activity_idx=np.asarray(act_idx, dtype=np.int64),
        event_resource_idx=np.asarray(res_idx, dtype=np.int64),
        event_gateway_idx=np.asarray(gw_idx, dtype=np.int64),
        event_chosen_target_idx=np.asarray(tgt_idx, dtype=np.int64),
        object_ids=object_ids,
        object_type_idx=object_type_idx,
        follows_edge_index=_to_edge_array(follows_src, follows_dst),
        follows_edge_cases=follows_cases,
        reads_edge_index=_to_edge_array(reads_src, reads_dst),
        writes_edge_index=_to_edge_array(writes_src, writes_dst),
        activity_to_idx=activity_to_idx,
        resource_to_idx=resource_to_idx,
        gateway_to_idx=gateway_to_idx,
        chosen_target_to_idx=chosen_target_to_idx,
        object_type_to_idx=object_type_to_idx,
        norm_scales=norm_scales,
    )


def sample_balanced_intra_case_negatives(
    pos_edge_index: np.ndarray,
    events: Sequence[Dict[str, Any]],
    *,
    allowed_cases: Optional[Set[str]] = None,
    neg_to_pos_ratio: float = 1.0,
    seed: int = 42,
    include_reverse_hard_negatives: bool = True,
) -> np.ndarray:
    """
    Sample directed negative ``(u, v)`` pairs *directly within each case* so
    training and evaluation achieve exact class balance (e.g. 1:1) instead of
    the ~99:1 imbalance caused by global negative sampling + post-filtering.

    When ``include_reverse_hard_negatives=True``, reverse pairs ``(v, u)`` of
    true chronological transitions are valid hard negatives that force a
    directed decoder to learn temporal ordering rather than mere co-occurrence.
    """
    rng = np.random.default_rng(seed)
    pos_set: Set[Tuple[int, int]] = set(
        zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist())
    )

    nodes_by_case: Dict[str, List[int]] = defaultdict(list)
    for idx, ev in enumerate(events):
        cid = ev["case_id"]
        if allowed_cases is None or cid in allowed_cases:
            nodes_by_case[cid].append(idx)

    pos_in_scope = [
        (int(u), int(v))
        for u, v in zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist())
        if allowed_cases is None or events[u]["case_id"] in allowed_cases
    ]
    num_desired = int(round(len(pos_in_scope) * neg_to_pos_ratio))
    if num_desired <= 0:
        return np.empty((2, 0), dtype=np.int64)

    candidate_negatives: List[Tuple[int, int]] = []
    for cid, node_indices in nodes_by_case.items():
        if len(node_indices) < 2:
            continue
        for u in node_indices:
            for v in node_indices:
                if u == v:
                    continue
                if (u, v) in pos_set:
                    continue
                if not include_reverse_hard_negatives and (v, u) in pos_set:
                    continue
                candidate_negatives.append((u, v))

    if not candidate_negatives:
        return np.empty((2, 0), dtype=np.int64)

    if len(candidate_negatives) > num_desired:
        chosen_idx = rng.choice(len(candidate_negatives), size=num_desired, replace=False)
        selected = [candidate_negatives[int(i)] for i in chosen_idx]
    else:
        selected = candidate_negatives

    arr = np.asarray(selected, dtype=np.int64).T
    return arr
