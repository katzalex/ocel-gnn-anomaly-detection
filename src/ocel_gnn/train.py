"""
train.py — Leak-free training, evaluation, and end-to-end CLI pipeline for
Heterogeneous GAT structural anomaly detection on OCEL 2.0 process graphs.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from .anomaly import (
    aggregate_activity_anomalies,
    aggregate_case_anomalies,
    score_edges_from_probs,
)
from .features import extract_ocel_features, split_cases
from .graph_builder import build_hetero_data, build_leak_free_splits, build_vocab_sizes
from .models import create_hetero_gat_autoencoder
from .simulator import (
    get_project_root,
    load_process_config,
    simulate_ocel_log,
    summarize_ocel_log,
)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_training_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    preds = (probs >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probs))
        metrics["pr_auc"] = float(average_precision_score(y_true, probs))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def train_and_evaluate(
    cfg: Dict[str, Any],
    *,
    ocel_override: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the full leak-free simulate -> featurize -> train -> anomaly-score pipeline."""
    import torch
    import torch.nn.functional as F

    root = get_project_root()
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    # 1. Load or simulate OCEL 2.0 log
    sim_cfg = cfg["simulation"]
    if ocel_override is not None:
        ocel = ocel_override
    else:
        proc_path = Path(sim_cfg["process_config"])
        if not proc_path.is_absolute():
            proc_path = root / proc_path
        proc_cfg = load_process_config(proc_path)
        ocel = simulate_ocel_log(
            proc_cfg,
            variant=sim_cfg.get("variant", "as_is"),
            num_cases=int(sim_cfg.get("num_cases", 1000)),
            seed=seed,
            max_steps_per_case=int(sim_cfg.get("max_steps_per_case", 80)),
        )
    log_stats = summarize_ocel_log(ocel)

    # 2. Case-level split BEFORE fitting normalization scales
    all_case_ids = [
        str(ev.get("ocel:vmap", {}).get("sim_case_id_attr", "UNKNOWN"))
        for ev in ocel["ocel:events"].values()
    ]
    split_cfg = cfg["split"]
    case_split = split_cases(
        all_case_ids,
        train_ratio=float(split_cfg.get("train_case_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_case_ratio", 0.15)),
        seed=seed,
    )

    dataset = extract_ocel_features(ocel, train_cases=case_split.train_cases)
    data = build_hetero_data(dataset)
    splits = build_leak_free_splits(
        dataset,
        data,
        case_split,
        neg_to_pos_ratio_train=float(split_cfg.get("neg_to_pos_ratio_train", 1.0)),
        neg_to_pos_ratio_eval=float(split_cfg.get("neg_to_pos_ratio_eval", 1.0)),
        seed=seed,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    mcfg = cfg["model"]
    vocab_sizes = build_vocab_sizes(dataset)
    emb_dims = {
        "activity": int(mcfg.get("embedding_dim_activity", 32)),
        "resource": int(mcfg.get("embedding_dim_resource", 16)),
        "gateway": int(mcfg.get("embedding_dim_gateway", 16)),
        "object_type": int(mcfg.get("embedding_dim_object_type", 32)),
    }
    model = create_hetero_gat_autoencoder(
        data.metadata(),
        num_event_numeric_features=dataset.event_numeric.shape[1],
        vocab_sizes=vocab_sizes,
        embedding_dims=emb_dims,
        hidden_channels=int(mcfg.get("hidden_channels", 64)),
        out_channels=int(mcfg.get("out_channels", 64)),
        num_layers=int(mcfg.get("num_layers", 2)),
        heads=int(mcfg.get("heads", 2)),
        dropout=float(mcfg.get("dropout", 0.15)),
        decoder_type=str(mcfg.get("decoder_type", "directed_mlp")),
    ).to(device)

    x_dict = {
        "event": {
            "x_numeric": data["event"].x_numeric.to(device),
            "activity_idx": data["event"].activity_idx.to(device),
            "resource_idx": data["event"].resource_idx.to(device),
            "gateway_id_idx": data["event"].gateway_id_idx.to(device),
            "chosen_target_idx": data["event"].chosen_target_idx.to(device),
        },
        "object": {
            "type_idx": data["object"].type_idx.to(device),
        },
    }

    def _move_split(sp):
        return (
            {k: v.to(device) for k, v in sp.msg_edge_index_dict.items()},
            sp.edge_label_index.to(device),
            sp.edge_label.to(device),
        )

    tr_msg, tr_idx, tr_lbl = _move_split(splits["train"])
    va_msg, va_idx, va_lbl = _move_split(splits["val"])
    te_msg, te_idx, te_lbl = _move_split(splits["test"])

    tcfg = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )
    epochs = int(tcfg.get("epochs", 200))
    patience = int(tcfg.get("patience", 30))
    min_delta = float(tcfg.get("min_delta", 1e-4))

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for _epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(x_dict, tr_msg, tr_idx)
        loss = F.binary_cross_entropy_with_logits(logits, tr_lbl)
        if torch.isfinite(loss):
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(x_dict, va_msg, va_idx)
            val_loss = float(F.binary_cross_entropy_with_logits(val_logits, va_lbl).item())

        if val_loss + min_delta < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(x_dict, va_msg, va_idx)[0]).cpu().numpy()
        test_probs = torch.sigmoid(model(x_dict, te_msg, te_idx)[0]).cpu().numpy()

    val_metrics = _compute_binary_metrics(va_lbl.cpu().numpy(), val_probs)
    test_metrics = _compute_binary_metrics(te_lbl.cpu().numpy(), test_probs)

    # Anomaly scoring on held-out test edges
    edge_df = score_edges_from_probs(
        te_idx.cpu().numpy(),
        te_lbl.cpu().numpy(),
        test_probs,
        dataset.events,
    )
    activity_df = aggregate_activity_anomalies(edge_df)
    case_df = aggregate_case_anomalies(edge_df)

    summary = {
        "log_stats": log_stats,
        "best_val_loss": best_val_loss,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "top_activities": activity_df.head(10).to_dict(orient="records"),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        activity_df.to_csv(output_dir / "activity_anomalies.csv", index=False)
        case_df.to_csv(output_dir / "case_anomalies.csv", index=False)

    return summary


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Run the BPMN -> OCEL 2.0 -> HeteroGAT anomaly detection pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs" / "gat_default.yaml",
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--variant",
        choices=["as_is", "parallel"],
        default=None,
        help="Optional override for process variant.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs" / "gat_run",
        help="Directory for metrics and anomaly CSV outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print pipeline plan without launching PyTorch.",
    )
    parser.add_argument(
        "--simulate-only",
        action="store_true",
        help="Run simulation + leak-free feature/split validation without PyTorch training.",
    )
    args = parser.parse_args(argv)

    cfg = load_training_config(args.config)
    if args.variant is not None:
        cfg["simulation"]["variant"] = args.variant

    if args.dry_run:
        print("Resolved OCEL-GNN Pipeline Plan:")
        print(yaml.safe_dump(cfg, sort_keys=False))
        return

    if args.simulate_only:
        sim_cfg = cfg["simulation"]
        proc_path = Path(sim_cfg["process_config"])
        if not proc_path.is_absolute():
            proc_path = root / proc_path
        proc_cfg = load_process_config(proc_path)
        ocel = simulate_ocel_log(
            proc_cfg,
            variant=sim_cfg.get("variant", "as_is"),
            num_cases=int(sim_cfg.get("num_cases", 1000)),
            seed=int(cfg.get("seed", 42)),
        )
        stats = summarize_ocel_log(ocel)
        case_ids = [ev["ocel:vmap"]["sim_case_id_attr"] for ev in ocel["ocel:events"].values()]
        cs = split_cases(case_ids, seed=int(cfg.get("seed", 42)))
        ds = extract_ocel_features(ocel, train_cases=cs.train_cases)
        print("Simulation & Feature Validation Complete:")
        print(f"  OCEL stats   : {stats}")
        print(f"  Case split   : train={len(cs.train_cases)}, val={len(cs.val_cases)}, test={len(cs.test_cases)}")
        print(f"  Graph edges  : follows={ds.follows_edge_index.shape[1]}, reads={ds.reads_edge_index.shape[1]}, writes={ds.writes_edge_index.shape[1]}")
        return

    summary = train_and_evaluate(cfg, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli_main()
