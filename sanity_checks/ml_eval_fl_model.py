#!/usr/bin/env python3
"""Minimal eval-only script: run ML loader + ML metrics on an FL checkpoint.
PYTHONPATH=/home/mkrause/teloeken-master/ml_pipeline:/home/mkrause/teloeken-master \
/home/mkrause/pipeline_venv/bin/python /home/mkrause/bachelorthesis/tools/fl_pipeline/sanity_checks/ml_eval_fl_model.py \
  --ml-root /home/mkrause/teloeken-master \
  --ml-config /data/kisshome-datasets/update_detection/results_test/hue_ml_fl_comparison_2026-01-15_09-24-01/hue_ml_fl_comparison.yaml \
  --test-dir /data/kisshome-datasets/update_detection/results_test/hue_ml_fl_comparison_2026-01-15_09-24-01/dataset/combine_all/test \
  --fl-model /data/kisshome-datasets/update_detection/fl_pipeline_test/run_20260125_084647_hue_central_ml_sanity/artifacts \
  --families gafgyt,moobot
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_curve, auc, precision_score, recall_score, f1_score, average_precision_score, confusion_matrix


def _add_ml_root(ml_root: Path) -> None:
    if str(ml_root) not in sys.path:
        sys.path.insert(0, str(ml_root))


def _load_fl_model(path: Path) -> torch.nn.Module:
    path = path.expanduser().resolve()
    if path.is_dir():
        best = path / "global_best.pt"
        if best.exists():
            return torch.load(best, map_location="cpu", weights_only=False)
        candidates = sorted(path.glob("global_round_*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No FL checkpoints found in {path}")
        return torch.load(candidates[-1], map_location="cpu", weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False)


def _threshhold_split(scores_by_device: Dict[int, np.ndarray], labels_by_device: Dict[int, np.ndarray], split: float, seed: int):
    thresh_scores = []
    thresh_labels = []
    val_scores = []
    val_labels = []
    for device_id, scores in scores_by_device.items():
        labels = labels_by_device[device_id]
        n = len(scores)
        if n == 0:
            continue
        rng = np.random.RandomState(seed + int(device_id))
        idx = np.arange(n)
        rng.shuffle(idx)
        split_idx = int(n * (1 - split))
        split_idx = max(1, min(split_idx, n - 1))
        thresh_idx = idx[:split_idx]
        val_idx = idx[split_idx:]
        thresh_scores.append(scores[thresh_idx])
        thresh_labels.append(labels[thresh_idx])
        val_scores.append(scores[val_idx])
        val_labels.append(labels[val_idx])
    return (
        np.concatenate(thresh_scores) if thresh_scores else np.array([]),
        np.concatenate(thresh_labels) if thresh_labels else np.array([]),
        np.concatenate(val_scores) if val_scores else np.array([]),
        np.concatenate(val_labels) if val_labels else np.array([]),
    )


def _balanced_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(labels, scores)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


def _metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = scores > threshold
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    fpr, tpr, _ = roc_curve(labels, scores)
    auc_score = auc(fpr, tpr)
    avg_precision = average_precision_score(labels, scores)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc_score": float(auc_score),
        "average_precision": float(avg_precision),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "accuracy": float(accuracy),
    }


def _extract_eval_labels(batch) -> torch.Tensor:
    # ML eval loaders yield (x, target, eval_label). We want eval_label "contains".
    eval_label = batch[2] if isinstance(batch, (list, tuple)) and len(batch) > 2 else batch[1]
    if isinstance(eval_label, (list, tuple)):
        eval_label = eval_label[0]
    if isinstance(eval_label, torch.Tensor):
        labels = eval_label
    else:
        labels = torch.as_tensor(eval_label)
    # Binarize if labels are continuous proportions.
    if labels.dtype.is_floating_point:
        labels = labels > 0
    return labels.to(torch.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml-root", default="/home/mkrause/teloeken-master", help="Path to ML pipeline repo")
    parser.add_argument("--ml-config", required=True, help="Path to ML config YAML")
    parser.add_argument("--test-dir", required=True, help="Path to test parquet directory")
    parser.add_argument("--fl-model", required=True, help="Path to FL checkpoint or run artifacts dir")
    parser.add_argument("--split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--families", default="gafgyt,moobot", help="Comma-separated family filters")
    parser.add_argument("--num-workers", type=int, default=0, help="Override ML dataloader num_workers")
    parser.add_argument("--pin-memory", action="store_true", help="Force pin_memory true in dataloaders")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    ml_root = Path(args.ml_root).expanduser().resolve()
    _add_ml_root(ml_root)

    from config_parser import load_ml_config, get_random_seed
    from dataset_loader import DataModule

    config = load_ml_config(args.ml_config)
    try:
        config["ml"]["common"]["dataloader"]["num_workers"] = int(args.num_workers)
        if not args.pin_memory:
            config["ml"]["common"]["dataloader"]["pin_memory"] = False
    except Exception:
        pass
    seed = get_random_seed(config)
    dm = DataModule(config, Path(args.test_dir))

    model = _load_fl_model(Path(args.fl_model))
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    results: Dict[str, Dict[str, float]] = {}
    for family in [f.strip() for f in args.families.split(",") if f.strip()]:
        loaders = dm.eval_loaders(file_filter=family)
        scores_by_device = {}
        labels_by_device = {}
        for device_id, loader in loaders.items():
            scores = []
            labels = []
            for batch in loader:
                xb = batch[0].to(device)
                yb = _extract_eval_labels(batch)
                with torch.no_grad():
                    s = model.compute_anomaly_score(xb).detach().cpu().numpy()
                scores.append(s)
                labels.append(yb.detach().cpu().numpy())
            if scores:
                scores_by_device[device_id] = np.concatenate(scores)
                labels_by_device[device_id] = np.concatenate(labels)

        thresh_scores, thresh_labels, val_scores, val_labels = _threshhold_split(
            scores_by_device, labels_by_device, args.split, seed
        )
        if len(thresh_scores) == 0 or len(val_scores) == 0:
            print(f"[warn] No data for family {family}")
            continue
        threshold = _balanced_threshold(thresh_scores, thresh_labels)
        results[family] = _metrics(val_scores, val_labels, threshold)

    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
