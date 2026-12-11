"""
graph_builder.py — PyTorch Geometric HeteroData construction with strict
case-level train/val/test separation and zero message-passing edge leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from .features import (
    CaseSplit,
    OcelFeatureDataset,
    sample_balanced_intra_case_negatives,
)

FOLLOWS_EDGE_TYPE = ("event", "follows", "event")
READS_EDGE_TYPE = ("event", "reads", "object")
WRITES_EDGE_TYPE = ("event", "writes", "object")
REV_READS_EDGE_TYPE = ("object", "read_by", "event")
REV_WRITES_EDGE_TYPE = ("object", "written_by", "event")


@dataclass
class LinkPredictionSplit:
    """Leak-free message-passing and supervision tensors for a single split."""

    msg_edge_index_dict: Dict[Tuple[str, str, str], Any]
    edge_label_index: Any  # shape (2, E_pos + E_neg)
    edge_label: Any  # shape (E_pos + E_neg,) float32


def build_hetero_data(dataset: OcelFeatureDataset) -> Any:
    """Convert an ``OcelFeatureDataset`` into a PyTorch Geometric ``HeteroData`` graph."""
    import torch
    from torch_geometric.data import HeteroData

    data = HeteroData()
    data["event"].x_numeric = torch.from_numpy(dataset.event_numeric).float()
    data["event"].activity_idx = torch.from_numpy(dataset.event_activity_idx).long()
    data["event"].resource_idx = torch.from_numpy(dataset.event_resource_idx).long()
    data["event"].gateway_id_idx = torch.from_numpy(dataset.event_gateway_idx).long()
    data["event"].chosen_target_idx = torch.from_numpy(dataset.event_chosen_target_idx).long()
    data["event"].num_nodes = len(dataset.events)

    data["object"].type_idx = torch.from_numpy(dataset.object_type_idx).long()
    data["object"].num_nodes = len(dataset.object_ids)

    data[FOLLOWS_EDGE_TYPE].edge_index = torch.from_numpy(dataset.follows_edge_index).long()

    reads_ei = torch.from_numpy(dataset.reads_edge_index).long()
    writes_ei = torch.from_numpy(dataset.writes_edge_index).long()
    data[READS_EDGE_TYPE].edge_index = reads_ei
    data[REV_READS_EDGE_TYPE].edge_index = (
        reads_ei.flip(0) if reads_ei.numel() > 0 else torch.empty((2, 0), dtype=torch.long)
    )
    data[WRITES_EDGE_TYPE].edge_index = writes_ei
    data[REV_WRITES_EDGE_TYPE].edge_index = (
        writes_ei.flip(0) if writes_ei.numel() > 0 else torch.empty((2, 0), dtype=torch.long)
    )
    return data


def build_leak_free_splits(
    dataset: OcelFeatureDataset,
    data: Any,
    case_split: CaseSplit,
    *,
    neg_to_pos_ratio_train: float = 1.0,
    neg_to_pos_ratio_eval: float = 1.0,
    train_supervision_ratio: float = 0.30,
    seed: int = 42,
) -> Dict[str, LinkPredictionSplit]:
    """
    Build strictly disjoint train / val / test link-prediction splits where
    supervision edges are **excluded** from the message-passing ``follows``
    graph during encoding (fixing direct message-passing target leakage).

    - **Train:** ``(1 - train_supervision_ratio)`` of train-case ``follows``
      edges serve as message-passing context; the remaining train-case edges
      form positive supervision targets paired with balanced intra-case negatives.
    - **Val / Test:** Message passing uses only train-case ``follows`` edges
      (plus object relations); held-out val/test ``follows`` edges are never
      exposed to the encoder before scoring.
    """
    import torch

    rng = np.random.default_rng(seed)
    edge_cases = np.asarray(dataset.follows_edge_cases)
    all_follows = dataset.follows_edge_index

    train_mask = np.isin(edge_cases, list(case_split.train_cases))
    val_mask = np.isin(edge_cases, list(case_split.val_cases))
    test_mask = np.isin(edge_cases, list(case_split.test_cases))

    train_edges_all = all_follows[:, train_mask]
    val_pos_edges = all_follows[:, val_mask]
    test_pos_edges = all_follows[:, test_mask]

    # Disjoint split of train edges into message-passing vs. supervision edges
    n_train_e = train_edges_all.shape[1]
    perm = rng.permutation(n_train_e)
    n_sup = max(1, int(round(n_train_e * train_supervision_ratio))) if n_train_e > 1 else n_train_e
    sup_idx = perm[:n_sup]
    msg_idx = perm[n_sup:] if n_train_e > 1 else perm

    train_sup_pos = train_edges_all[:, sup_idx]
    train_msg_follows = train_edges_all[:, msg_idx]

    def _make_msg_dict(follows_arr: np.ndarray) -> Dict[Tuple[str, str, str], Any]:
        d = dict(data.edge_index_dict)
        d[FOLLOWS_EDGE_TYPE] = torch.from_numpy(follows_arr).long()
        return d

    def _assemble_split(
        msg_follows: np.ndarray,
        pos_arr: np.ndarray,
        allowed_cases: set[str],
        ratio: float,
        split_seed: int,
    ) -> LinkPredictionSplit:
        neg_arr = sample_balanced_intra_case_negatives(
            all_follows,
            dataset.events,
            allowed_cases=allowed_cases,
            neg_to_pos_ratio=ratio,
            seed=split_seed,
            include_reverse_hard_negatives=True,
        )
        pos_t = torch.from_numpy(pos_arr).long()
        neg_t = torch.from_numpy(neg_arr).long()
        edge_label_index = torch.cat([pos_t, neg_t], dim=-1)
        edge_label = torch.cat(
            [
                torch.ones(pos_t.size(1), dtype=torch.float32),
                torch.zeros(neg_t.size(1), dtype=torch.float32),
            ],
            dim=0,
        )
        return LinkPredictionSplit(
            msg_edge_index_dict=_make_msg_dict(msg_follows),
            edge_label_index=edge_label_index,
            edge_label=edge_label,
        )

    return {
        "train": _assemble_split(
            train_msg_follows,
            train_sup_pos,
            case_split.train_cases,
            neg_to_pos_ratio_train,
            seed + 1,
        ),
        "val": _assemble_split(
            train_edges_all,
            val_pos_edges,
            case_split.val_cases,
            neg_to_pos_ratio_eval,
            seed + 2,
        ),
        "test": _assemble_split(
            train_edges_all,
            test_pos_edges,
            case_split.test_cases,
            neg_to_pos_ratio_eval,
            seed + 3,
        ),
    }


def build_vocab_sizes(dataset: OcelFeatureDataset) -> Dict[str, int]:
    """Return embedding table sizes (+1 reserved padding/unknown index per vocab)."""
    return {
        "activity": len(dataset.activity_to_idx) + 1,
        "resource": len(dataset.resource_to_idx) + 1,
        "gateway_id": len(dataset.gateway_to_idx) + 1,
        "chosen_target": len(dataset.chosen_target_to_idx) + 1,
        "object_type": len(dataset.object_type_to_idx) + 1,
    }
