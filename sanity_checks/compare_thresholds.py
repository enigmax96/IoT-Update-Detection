#!/usr/bin/env python3
"""Compare ML vs FL threshold computation on a fixed score set.
/home/mkrause/pipeline_venv/bin/python /home/mkrause/bachelorthesis/tools/fl_pipeline/sanity_checks/sanity_checks/compare_thresholds.py \
  --ml-root /home/mkrause/teloeken-master \
  --ml-config /data/kisshome-datasets/update_detection/results_test/hue_ml_fl_comparison_2026-01-15_09-24-01/hue_ml_fl_comparison.yaml \
  --test-dir /data/kisshome-datasets/update_detection/results_test/hue_ml_fl_comparison_2026-01-15_09-24-01/dataset/combine_all/test \
  --fl-model /data/kisshome-datasets/update_detection/fl_pipeline_test/run_20260125_084647_hue_central_ml_sanity/artifacts \
  --families gafgyt,moobot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_curve


def _add_ml_root(ml_root: Path) -> None:
    ml_root = ml_root.expanduser().resolve()
    for path in (ml_root / "ml_pipeline", ml_root):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _add_fl_root() -> None:
    fl_root = Path(__file__).resolve().parents[1]
    if str(fl_root) not in sys.path:
        sys.path.insert(0, str(fl_root))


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


def _extract_label_components(eval_label) -> Tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(eval_label, (list, tuple)):
        contains = eval_label[0]
        percent = eval_label[1] if len(eval_label) > 1 else None
    else:
        contains = eval_label
        percent = None
    if not isinstance(contains, torch.Tensor):
        contains = torch.as_tensor(contains)
    if percent is not None and not isinstance(percent, torch.Tensor):
        percent = torch.as_tensor(percent)
    return contains, percent


def _binarize_contains(labels: torch.Tensor) -> torch.Tensor:
    if labels.dtype.is_floating_point:
        return (labels > 0).to(torch.int64)
    return labels.to(torch.int64)


def _threshold_split(
    scores_by_device: Dict[int, np.ndarray],
    labels_by_device: Dict[int, np.ndarray],
    split: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _ml_balanced_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(labels, scores)
    j_scores = tpr - fpr
    threshold = thresholds[int(np.argmax(j_scores))]
    if np.isnan(threshold) or np.isinf(threshold):
        threshold = np.median(scores)
    return float(threshold)


def _ml_high_tpr_threshold(scores: np.ndarray, labels: np.ndarray, min_tpr: float) -> float:
    fpr, tpr, thresholds = roc_curve(labels, scores)
    valid_idx = np.where(tpr >= min_tpr)[0]
    if valid_idx.size:
        threshold = thresholds[valid_idx[-1]]
    else:
        threshold = thresholds[-1] if len(thresholds) else np.min(scores)
    if np.isnan(threshold) or np.isinf(threshold):
        threshold = np.min(scores)
    return float(threshold)


def _ml_low_fpr_threshold(scores: np.ndarray, labels: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, thresholds = roc_curve(labels, scores)
    valid_idx = np.where(fpr <= max_fpr)[0]
    if valid_idx.size:
        threshold = thresholds[valid_idx[0]]
    else:
        threshold = np.max(scores) + 1e-6
    if np.isnan(threshold) or np.isinf(threshold):
        threshold = np.max(scores)
    return float(threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml-root", default="/home/mkrause/teloeken-master")
    parser.add_argument("--ml-config", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--fl-model", required=True)
    parser.add_argument("--families", default="gafgyt,moobot")
    parser.add_argument("--split", type=float, default=0.2)
    parser.add_argument("--label-mode", choices=("contains", "percentage"), default="contains")
    parser.add_argument("--min-tpr", type=float, default=0.95)
    parser.add_argument("--max-fpr", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    _add_ml_root(Path(args.ml_root))
    _add_fl_root()

    from config_parser import load_ml_config, get_random_seed
    from dataset_loader import DataModule
    from pipeline.runtime_utils import compute_roc_thresholds

    ml_config = load_ml_config(args.ml_config)
    try:
        ml_config["ml"]["common"]["dataloader"]["num_workers"] = int(args.num_workers)
        if not args.pin_memory:
            ml_config["ml"]["common"]["dataloader"]["pin_memory"] = False
    except Exception:
        pass
    seed = get_random_seed(ml_config)
    dm = DataModule(ml_config, Path(args.test_dir))

    model = _load_fl_model(Path(args.fl_model))
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    output = {}
    for family in [f.strip() for f in args.families.split(",") if f.strip()]:
        loaders = dm.eval_loaders(file_filter=family)
        scores_by_device: Dict[int, np.ndarray] = {}
        labels_by_device: Dict[int, np.ndarray] = {}

        for device_id, loader in loaders.items():
            scores = []
            labels = []
            for batch in loader:
                xb = batch[0].to(device)
                contains, percent = _extract_label_components(batch[2] if len(batch) > 2 else batch[1])
                if args.label_mode == "percentage":
                    if percent is None:
                        raise SystemExit("percentage label_mode requested but no percentage labels found.")
                    label_tensor = percent
                else:
                    label_tensor = contains
                label_tensor = _binarize_contains(label_tensor)
                with torch.no_grad():
                    s = model.compute_anomaly_score(xb).detach().cpu().numpy()
                scores.append(s)
                labels.append(label_tensor.detach().cpu().numpy())
            if scores:
                scores_by_device[int(device_id)] = np.concatenate(scores)
                labels_by_device[int(device_id)] = np.concatenate(labels)

        thresh_scores, thresh_labels, _, _ = _threshold_split(
            scores_by_device, labels_by_device, args.split, seed
        )
        if thresh_scores.size == 0:
            print(f"[warn] No scores for family {family}")
            continue
        if len(np.unique(thresh_labels)) < 2:
            print(f"[warn] Not enough label variety for family {family}")
            continue

        ml_thresholds = {
            "balanced": _ml_balanced_threshold(thresh_scores, thresh_labels),
            "high_tpr": _ml_high_tpr_threshold(thresh_scores, thresh_labels, args.min_tpr),
            "low_fpr": _ml_low_fpr_threshold(thresh_scores, thresh_labels, args.max_fpr),
        }

        fl_thresholds = compute_roc_thresholds(
            torch.tensor(thresh_scores),
            torch.tensor(thresh_labels),
            min_tpr=args.min_tpr,
            max_fpr=args.max_fpr,
            cutoff=0.0,
            mode="contains",
        )

        diffs = {k: float(ml_thresholds[k] - fl_thresholds.get(k, float("nan"))) for k in ml_thresholds.keys()}

        output[family] = {
            "thresholds_ml": ml_thresholds,
            "thresholds_fl": fl_thresholds,
            "threshold_deltas": diffs,
            "score_stats": {
                "min": float(np.min(thresh_scores)),
                "max": float(np.max(thresh_scores)),
                "mean": float(np.mean(thresh_scores)),
                "std": float(np.std(thresh_scores)),
            },
            "label_stats": {
                "pos": int(np.sum(thresh_labels)),
                "total": int(len(thresh_labels)),
            },
        }

    print(json.dumps(output, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
