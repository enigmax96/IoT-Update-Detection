"""Utilities to compare FL run metrics against baseline ML results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Any

import pandas as pd
import torch
import numpy as np

from pipeline.config import ExperimentConfig
from pipeline.data_manager import discover_device_files, _extract_device_id, _extract_family_from_name
from pipeline.runtime_utils import (
    build_anomaly_dataloader,
    build_stream_dataloader,
    reconstruction_errors,
    anomaly_metrics,
    compute_roc_thresholds,
    pick_threshold,
)


def _find_baselines(cfg: ExperimentConfig) -> List[Path]:
    baseline_dir = cfg.comparison.baseline_dir
    candidates = sorted(baseline_dir.glob("base_*.json"))
    if not candidates:
        print(f"[compare] No baseline files matching base_*.json in {baseline_dir}")
        return []
    if len(candidates) > 1:
        print(f"[compare] Multiple baseline files found; comparing all {len(candidates)} files")
    return candidates


def _load_baseline_metrics(cfg: ExperimentConfig) -> List[Tuple[Optional[Dict[str, float]], Optional[str], Optional[str]]]:
    """Return list of (metrics, path_str, family) for each baseline file."""
    baselines: List[Tuple[Optional[Dict[str, float]], Optional[str], Optional[str]]] = []
    slice_key = cfg.comparison.baseline_slice_key
    scenario_key = cfg.comparison.baseline_scenario
    for baseline_path in _find_baselines(cfg):
        try:
            data = json.loads(baseline_path.read_text())
        except Exception as exc:
            print(f"[compare] Failed to read baseline {baseline_path}: {exc}")
            baselines.append((None, str(baseline_path), None))
            continue
        if slice_key not in data:
            print(f"[compare] slice_key '{slice_key}' not in baseline file {baseline_path}")
            baselines.append((None, str(baseline_path), None))
            continue
        slice_obj: Any = data[slice_key]
        if isinstance(slice_obj, dict) and "contains" in slice_obj:
            slice_obj = slice_obj["contains"]
        if scenario_key not in slice_obj:
            print(f"[compare] scenario '{scenario_key}' not in baseline slice '{slice_key}'")
            baselines.append((None, str(baseline_path), None))
            continue
        metrics = slice_obj[scenario_key]
        family = _extract_family(baseline_path.name)
        baselines.append((metrics, str(baseline_path), family))
    return baselines


def _specificity_from_baseline(metrics: Dict[str, float]) -> Optional[float]:
    tn = metrics.get("true_negatives")
    fp = metrics.get("false_positives")
    if tn is None or fp is None:
        return None
    denom = tn + fp
    return (tn / denom) if denom else None


def _specificity_from_fl(metrics: Dict[str, float]) -> Optional[float]:
    tn = metrics.get("tn")
    fp = metrics.get("fp")
    if tn is None or fp is None:
        return None
    denom = tn + fp
    return (tn / denom) if denom else None


def _plot_family_comparison(
    run_dir: Path,
    family: str,
    baseline_metrics: Dict[str, float],
    fl_metrics: Dict[str, float],
    metric_keys: List[str],
) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"[compare] Skipping plot for {family}: matplotlib unavailable ({exc})")
        return

    base_vals = []
    fl_vals = []
    for key in metric_keys:
        if key == "auc_score":
            base_vals.append(baseline_metrics.get("auc_score"))
            fl_vals.append(fl_metrics.get("auroc"))
        elif key == "average_precision":
            base_vals.append(baseline_metrics.get("average_precision"))
            fl_vals.append(fl_metrics.get("aupr"))
        elif key == "precision":
            base_vals.append(baseline_metrics.get("precision"))
            fl_vals.append(fl_metrics.get("precision"))
        elif key == "recall":
            base_vals.append(baseline_metrics.get("recall"))
            fl_vals.append(fl_metrics.get("recall"))
        elif key == "f1_score":
            base_vals.append(baseline_metrics.get("f1_score"))
            fl_vals.append(fl_metrics.get("f1"))
        elif key == "accuracy":
            base_vals.append(baseline_metrics.get("accuracy"))
            fl_vals.append(fl_metrics.get("accuracy"))
        elif key == "specificity":
            base_vals.append(_specificity_from_baseline(baseline_metrics))
            fl_vals.append(_specificity_from_fl(fl_metrics))

    x = np.arange(len(metric_keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, base_vals, width, label="ML")
    ax.bar(x + width / 2, fl_vals, width, label="FL")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_keys, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"ML vs FL metrics for family: {family}")
    ax.legend()
    fig.tight_layout()
    out_dir = run_dir / "metrics" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"comparison_{family}.png"
    fig.savefig(out_path)
    plt.close(fig)


def _load_fl_metrics(run_dir: Path, threshold_variant: str = "balanced") -> Optional[Dict[str, float]]:
    metrics_path = run_dir / "metrics" / "server.jsonl"
    if not metrics_path.exists():
        print(f"[compare] No server metrics found at {metrics_path}")
        return None
    try:
        lines = [ln for ln in metrics_path.read_text().splitlines() if ln.strip()]
        if not lines:
            return None
        best_record: Optional[Dict[str, float]] = None
        last_record: Optional[Dict[str, float]] = None
        for raw in lines:
            record = json.loads(raw)
            last_record = record
            es = record.get("early_stopping") or {}
            round_idx = record.get("round")
            best_round = es.get("best_round")
            # Prefer the record corresponding to the best round (as tracked by early stopping)
            if best_round is not None and round_idx == best_round:
                best_record = record
        if best_record:
            print(f"[compare] Using best-round metrics from round {best_record.get('round')}")
            record = best_record
        else:
            record = last_record
        if not record:
            return None
        # If metrics_by_threshold present, pick requested variant
        metrics_by_threshold = record.get("metrics_by_threshold") or {}
        if metrics_by_threshold and threshold_variant in metrics_by_threshold:
            # Carry the actual numeric threshold so per-family eval can run.
            selected = dict(metrics_by_threshold[threshold_variant])
            thresholds = record.get("thresholds") or {}
            if "threshold" not in selected:
                selected["threshold"] = thresholds.get(threshold_variant)
            return selected
        return record
    except Exception as exc:
        print(f"[compare] Failed to parse {metrics_path}: {exc}")
        return None


def _load_latest_model(run_dir: Path) -> Optional[Path]:
    artifacts_dir = run_dir / "artifacts"
    if not artifacts_dir.exists():
        return None
    best = artifacts_dir / "global_best.pt"
    if best.exists():
        return best
    candidates = sorted(artifacts_dir.glob("global_round_*.pt"))
    if candidates:
        return candidates[-1]
    return None


def _evaluate_family(
    run_dir: Path,
    family: str,
    cfg: ExperimentConfig,
    threshold: float,
    split_ratio: float = 0.2,
    threshold_variant: str = "balanced",
    use_family_thresholds: bool = False,
) -> Optional[Dict[str, float]]:
    """Evaluate the global model on a per-family test file if available."""
    if threshold is None:
        return None
    model_path = _load_latest_model(run_dir)
    if model_path is None:
        print(f"[compare] No model checkpoint found for family {family}")
        return None
    try:
        # weights_only=False to allow loading full model class (PyTorch 2.6 defaults to True)
        model = torch.load(model_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[compare] Failed to load model {model_path}: {exc}")
        return None
    device = torch.device("cpu")
    model.to(device)
    # Prefer per-device files to mirror ML's per-device 20% validation split.
    family_paths: List[Path] = []
    if cfg.data.global_test_dir and cfg.data.global_test_pattern:
        for path in discover_device_files(cfg.data.global_test_dir, cfg.data.global_test_pattern):
            if _extract_family_from_name(path) == family:
                family_paths.append(path)
    if family_paths:
        thresh_errs = []
        thresh_labels = []
        val_errs = []
        val_labels = []
        for idx, path in enumerate(sorted(family_paths)):
            if cfg.data.loader == "ml_stream":
                dl = build_stream_dataloader(
                    [path],
                    cfg.data.label_column,
                    batch_size=cfg.fl.batch_size,
                    shuffle=False,
                    drop_columns=cfg.anomaly.columns_to_drop,
                    val_ratio=0.0,
                    mode="eval",
                    seed=cfg.seed,
                )
            else:
                dl = build_anomaly_dataloader(
                    path,
                    cfg.data.label_column,
                    batch_size=cfg.fl.batch_size,
                    shuffle=False,
                    drop_columns=cfg.anomaly.columns_to_drop,
                )
            errs, labels = reconstruction_errors(model, dl, device)
            if not errs.numel():
                continue
            n = errs.numel()
            device_id = _extract_device_id(path)
            seed = cfg.seed + (device_id if device_id is not None else idx)
            rng = np.random.RandomState(seed)
            perm = rng.permutation(n)
            split_idx = int(n * (1 - split_ratio))
            if split_idx >= n:
                continue
            thresh_idx = perm[:split_idx]
            val_idx = perm[split_idx:]
            thresh_errs.append(errs[thresh_idx])
            thresh_labels.append(labels[thresh_idx])
            val_errs.append(errs[val_idx])
            val_labels.append(labels[val_idx])
        if not val_errs:
            return None
        val_errs_cat = torch.cat(val_errs, dim=0)
        val_labels_cat = torch.cat(val_labels, dim=0)
        thr = threshold
        if use_family_thresholds:
            thresh_errs_cat = torch.cat(thresh_errs, dim=0) if thresh_errs else torch.tensor([])
            thresh_labels_cat = torch.cat(thresh_labels, dim=0) if thresh_labels else torch.tensor([])
            thresholds_by_name = {}
            if thresh_errs_cat.numel():
                thresholds_by_name = compute_roc_thresholds(
                    thresh_errs_cat,
                    thresh_labels_cat,
                    min_tpr=0.95,
                    max_fpr=cfg.anomaly.target_fpr,
                    cutoff=cfg.anomaly.label_binarize_cutoff,
                    mode=cfg.anomaly.label_mode,
                )
                if not thresholds_by_name:
                    thresholds_by_name = {
                        "balanced": pick_threshold(
                            thresh_errs_cat,
                            thresh_labels_cat,
                            cfg.anomaly.target_fpr,
                            cfg.anomaly.label_binarize_cutoff,
                            mode=cfg.anomaly.label_mode,
                        )
                    }
            thr = thresholds_by_name.get(threshold_variant) or thresholds_by_name.get("balanced") or threshold
        if thr is None:
            return None
        return anomaly_metrics(
            val_errs_cat,
            val_labels_cat,
            thr,
            cfg.anomaly.label_binarize_cutoff,
            mode=cfg.anomaly.label_mode,
        )

    # Fallback: evaluate on staged per-family global test split.
    fam_csv = run_dir / "data_splits" / f"global_test_{family}.csv"
    fam_parquet = run_dir / "data_splits" / f"global_test_{family}.parquet"
    fam_path = fam_csv if fam_csv.exists() else fam_parquet if fam_parquet.exists() else None
    if fam_path is None:
        return None
    if cfg.data.loader == "ml_stream":
        dl = build_stream_dataloader(
            [fam_path],
            cfg.data.label_column,
            batch_size=cfg.fl.batch_size,
            shuffle=False,
            drop_columns=cfg.anomaly.columns_to_drop,
            val_ratio=0.0,
            mode="eval",
            seed=cfg.seed,
        )
    else:
        dl = build_anomaly_dataloader(
            fam_path,
            cfg.data.label_column,
            batch_size=cfg.fl.batch_size,
            shuffle=False,
            drop_columns=cfg.anomaly.columns_to_drop,
        )
    errs, labels = reconstruction_errors(model, dl, device)
    return anomaly_metrics(
        errs,
        labels,
        threshold,
        cfg.anomaly.label_binarize_cutoff,
        mode=cfg.anomaly.label_mode,
    )


def compare_with_baseline(cfg: ExperimentConfig, run_dir: Path) -> None:
    """Compare final-round FL metrics with baseline and write comparison.csv in run_dir/metrics."""
    if not cfg.comparison.enabled:
        print("[compare] comparison disabled in config")
        return
    baselines = _load_baseline_metrics(cfg)
    fl_metrics = _load_fl_metrics(run_dir, threshold_variant=cfg.comparison.threshold_variant)
    if not baselines or not fl_metrics:
        return

    metric_keys_plot = [
        "auc_score",
        "average_precision",
        "precision",
        "recall",
        "f1_score",
        "accuracy",
        "specificity",
    ]
    metric_keys_csv = metric_keys_plot + [
        "true_positives",
        "false_positives",
        "true_negatives",
        "false_negatives",
    ]

    rows = []
    family_results: Dict[str, Dict[str, float]] = {}
    if cfg.comparison.per_family_eval:
        thr = fl_metrics.get("threshold")
        if thr is not None:
            families = {b[2] for b in baselines if b[2]}
            for fam in families:
                metrics = _evaluate_family(
                    run_dir,
                    fam,
                    cfg,
                    thr,
                    split_ratio=0.2, # hard coded just like in ml pipeline
                    threshold_variant=cfg.comparison.threshold_variant,
                    use_family_thresholds=cfg.comparison.use_family_thresholds,
                )
                if metrics:
                    family_results[fam] = metrics

    baseline_by_family: Dict[str, Dict[str, float]] = {}
    for baseline_metrics, baseline_path, family in baselines:
        if not baseline_metrics:
            continue
        if family:
            baseline_by_family[family] = baseline_metrics
        for base_key in metric_keys_csv:
            if base_key == "specificity":
                base_val = _specificity_from_baseline(baseline_metrics)
            else:
                base_val = baseline_metrics.get(base_key)
            if family and family in family_results:
                fl_source = "family"
                fl_base = family_results[family]
            else:
                fl_source = "combined"
                fl_base = fl_metrics
            if base_key == "auc_score":
                fl_val = fl_base.get("auroc")
            elif base_key == "average_precision":
                fl_val = fl_base.get("aupr")
            elif base_key == "precision":
                fl_val = fl_base.get("precision")
            elif base_key == "recall":
                fl_val = fl_base.get("recall")
            elif base_key == "f1_score":
                fl_val = fl_base.get("f1")
            elif base_key == "accuracy":
                fl_val = fl_base.get("accuracy")
            elif base_key == "specificity":
                fl_val = _specificity_from_fl(fl_base)
            elif base_key == "true_positives":
                fl_val = fl_base.get("tp")
            elif base_key == "false_positives":
                fl_val = fl_base.get("fp")
            elif base_key == "true_negatives":
                fl_val = fl_base.get("tn")
            elif base_key == "false_negatives":
                fl_val = fl_base.get("fn")
            else:
                fl_val = None
            delta = fl_val - base_val if (base_val is not None and fl_val is not None) else None
            rows.append(
                {
                    "run_name": cfg.name,
                    "baseline_file": baseline_path or "",
                    "family": family or "",
                    "baseline_slice": cfg.comparison.baseline_slice_key,
                    "baseline_scenario": cfg.comparison.baseline_scenario,
                    "fl_source": fl_source,
                    "metric": base_key,
                    "ml_value": base_val,
                    "fl_value": fl_val,
                    "delta": delta,
                }
            )

    if baseline_by_family:
        for family, base_metrics in baseline_by_family.items():
            fl_base = family_results.get(family, fl_metrics)
            if not fl_base:
                continue
            _plot_family_comparison(run_dir, family, base_metrics, fl_base, metric_keys_plot)

    out_path = run_dir / "metrics" / "comparison.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"[compare] wrote baseline comparison to {out_path}")


def _extract_family(name: str) -> Optional[str]:
    """Infer malware family from baseline filename like base_0_<family>.json."""
    stem = Path(name).stem
    if stem.startswith("base_0_"):
        return stem.replace("base_0_", "", 1)
    parts = stem.split("_")
    if len(parts) >= 2:
        return parts[-1]
    return None
