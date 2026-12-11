"""
ocel_gnn — Synthetic BPMN-to-OCEL 2.0 simulation and Heterogeneous Graph Attention
Network (GAT) pipeline for structural process anomaly detection in data-scarce
environments.
"""

from .anomaly import (
    aggregate_activity_anomalies,
    aggregate_case_anomalies,
    score_edges_from_probs,
)
from .features import (
    CaseSplit,
    OcelFeatureDataset,
    extract_ocel_features,
    sample_balanced_intra_case_negatives,
    split_cases,
)
from .simulator import (
    load_process_config,
    parse_bpmn_xml,
    simulate_ocel_log,
    summarize_ocel_log,
)

__all__ = [
    "CaseSplit",
    "OcelFeatureDataset",
    "aggregate_activity_anomalies",
    "aggregate_case_anomalies",
    "extract_ocel_features",
    "load_process_config",
    "parse_bpmn_xml",
    "sample_balanced_intra_case_negatives",
    "score_edges_from_probs",
    "simulate_ocel_log",
    "split_cases",
    "summarize_ocel_log",
]
__version__ = "1.0.0"
