#!/usr/bin/env python3
"""Parity check between ML and FL pipelines (data + loss + one optimizer step).
/home/mkrause/pipeline_venv/bin/python /home/mkrause/bachelorthesis/tools/fl_pipeline/sanity_checks/compare_ml_fl_parity.py \
  --ml-root /home/mkrause/teloeken-master \
  --ml-config /data/kisshome-datasets/update_detection/results_test/hue_ml_fl_comparison_2026-01-15_09-24-01/hue_ml_fl_comparison.yaml \
  --fl-config /data/kisshome-datasets/update_detection/fl_pipeline_test/run_20260125_084647_hue_central_ml_sanity/config.yaml \
  --data-dir /data/kisshome-datasets/update_detection/results_test/hue_ml_fl_comparison_2026-01-15_09-24-01/dataset/combine_all/test \
  --file-filter gafgyt
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


def _add_ml_root(ml_root: Path) -> None:
    ml_root = ml_root.expanduser().resolve()
    for path in (ml_root / "ml_pipeline", ml_root):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _parse_device_id(path: Path) -> int | None:
    try:
        return int(path.stem.split("-")[1])
    except Exception:
        return None


def _choose_file(files: Iterable[Path], device_id: int | None, file_filter: str | None) -> Path:
    candidates = list(files)
    if file_filter:
        candidates = [f for f in candidates if file_filter in f.name]
    if device_id is not None:
        candidates = [f for f in candidates if _parse_device_id(f) == device_id]
    if not candidates:
        raise SystemExit("No parquet files matched the requested filters.")
    return sorted(candidates)[0]


def _extract_eval_labels(batch) -> torch.Tensor:
    eval_label = batch[2] if isinstance(batch, (list, tuple)) and len(batch) > 2 else batch[1]
    if isinstance(eval_label, (list, tuple)):
        eval_label = eval_label[0]
    if not isinstance(eval_label, torch.Tensor):
        eval_label = torch.as_tensor(eval_label)
    if eval_label.dtype.is_floating_point:
        eval_label = eval_label > 0
    return eval_label.to(torch.int64)


def _extract_features(batch) -> torch.Tensor:
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


def _flatten_features(x: torch.Tensor) -> torch.Tensor:
    if x.ndim <= 1:
        return x
    feat_dim = x.shape[-1]
    return x.reshape(-1, feat_dim)


def _summarize_batch(name: str, batch) -> Dict[str, float]:
    x = _extract_features(batch).float().cpu()
    labels = _extract_eval_labels(batch).cpu()
    x_flat = _flatten_features(x)
    summary = {
        f"{name}.shape": tuple(x.shape),
        f"{name}.feat_dim": int(x_flat.shape[-1]) if x_flat.ndim > 1 else int(x_flat.numel()),
        f"{name}.feat_mean": float(x_flat.mean().item()),
        f"{name}.feat_std": float(x_flat.std(unbiased=False).item()),
        f"{name}.feat_min": float(x_flat.min().item()),
        f"{name}.feat_max": float(x_flat.max().item()),
        f"{name}.label_pos": int(labels.sum().item()),
        f"{name}.label_total": int(labels.numel()),
    }
    return summary


def _build_ml_model(config: Dict, input_dim: int):
    from model_factory import build_model

    return build_model(config, input_dim)


def _build_ml_optimizer(model: torch.nn.Module, config: Dict) -> torch.optim.Optimizer:
    train_opts = config["ml"]["train"]["train_options"]
    optim_type = train_opts["optim"]["type"]
    lr = float(train_opts["optim"]["learning_rate"])
    weight_decay = float(train_opts["optim"].get("weight_decay", 0.0))
    optim_cls = getattr(torch.optim, optim_type)
    return optim_cls(model.parameters(), lr=lr, weight_decay=weight_decay)


def _run_ml_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, batch) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.compute_loss(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return float(loss.item())


def _run_fl_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch,
    grad_clip_norm: float | None,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x = _extract_features(batch)
    labels = _extract_eval_labels(batch)
    loss = model.compute_loss((x, x, labels))
    loss.backward()
    if grad_clip_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
    optimizer.step()
    return float(loss.item())


def _param_deltas(model: torch.nn.Module, base_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    deltas = {}
    state = model.state_dict()
    for name, _ in model.named_parameters():
        deltas[name] = state[name].detach().cpu() - base_state[name]
    return deltas


def _delta_stats(delta: Dict[str, torch.Tensor]) -> Dict[str, float]:
    flat = torch.cat([d.reshape(-1) for d in delta.values()]) if delta else torch.tensor([])
    if flat.numel() == 0:
        return {"delta_norm": 0.0, "delta_mean_abs": 0.0, "delta_max_abs": 0.0}
    return {
        "delta_norm": float(torch.norm(flat).item()),
        "delta_mean_abs": float(flat.abs().mean().item()),
        "delta_max_abs": float(flat.abs().max().item()),
    }


def _top_param_diffs(delta_a: Dict[str, torch.Tensor], delta_b: Dict[str, torch.Tensor], top_k: int = 5):
    diffs = []
    for name in delta_a.keys():
        diff = (delta_a[name] - delta_b[name]).reshape(-1)
        diffs.append((name, float(torch.norm(diff).item())))
    diffs.sort(key=lambda x: x[1], reverse=True)
    return diffs[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml-root", default="/home/mkrause/teloeken-master")
    parser.add_argument("--ml-config", required=True)
    parser.add_argument("--fl-config", required=True)
    parser.add_argument("--data-dir", required=True, help="Directory with parquet files to compare")
    parser.add_argument("--file", default=None, help="Optional explicit parquet file path")
    parser.add_argument("--file-filter", default=None, help="Substring to filter parquet files (e.g., 'gafgyt')")
    parser.add_argument("--device-id", type=int, default=None, help="Optional device id filter")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    ml_root = Path(args.ml_root)
    _add_ml_root(ml_root)

    from config_parser import load_ml_config, get_random_seed
    from dataset_loader import ParquetStream as MLParquetStream
    from pipeline.config import load_config
    from pipeline.stream_dataset import ParquetStream as FLParquetStream

    ml_config = load_ml_config(args.ml_config)
    seed = get_random_seed(ml_config)
    torch.manual_seed(seed)
    np.random.seed(seed)

    fl_config = load_config(Path(args.fl_config))

    parquet_dir = Path(args.data_dir).expanduser().resolve()
    if args.file:
        parquet_file = Path(args.file).expanduser().resolve()
        if not parquet_file.exists():
            raise SystemExit(f"Parquet file not found: {parquet_file}")
    else:
        parquet_file = _choose_file(parquet_dir.glob("*.parquet"), args.device_id, args.file_filter)

    print(f"Using parquet file: {parquet_file}")

    batch_size = args.batch_size or int(ml_config["ml"]["common"]["dataloader"]["batch_size"])

    ml_dataset = MLParquetStream(files=[parquet_file], config=ml_config, eval_mode=True)
    ml_loader = DataLoader(
        ml_dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        shuffle=False,
    )

    fl_dataset = FLParquetStream(
        files=[parquet_file],
        label_column=fl_config.data.label_column,
        drop_columns=fl_config.anomaly.columns_to_drop,
        eval_mode=True,
        weights=None,
        target_idx=None,
    )
    fl_loader = DataLoader(
        fl_dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        shuffle=False,
    )

    try:
        ml_batch = next(iter(ml_loader))
    except StopIteration:
        raise SystemExit("ML loader returned no batches.")
    try:
        fl_batch = next(iter(fl_loader))
    except StopIteration:
        raise SystemExit("FL loader returned no batches.")

    ml_summary = _summarize_batch("ml", ml_batch)
    fl_summary = _summarize_batch("fl", fl_batch)

    print("Data summary:")
    for key in sorted(ml_summary.keys()):
        print(f"  {key}: {ml_summary[key]}")
    for key in sorted(fl_summary.keys()):
        print(f"  {key}: {fl_summary[key]}")

    ml_x = _flatten_features(_extract_features(ml_batch).float().cpu())
    fl_x = _flatten_features(_extract_features(fl_batch).float().cpu())
    if ml_x.shape == fl_x.shape:
        diff = (ml_x - fl_x).abs()
        print(
            "Feature diff (ML - FL): "
            f"mean_abs={float(diff.mean().item()):.6f}, max_abs={float(diff.max().item()):.6f}"
        )
    else:
        print(f"Feature shapes differ: ml={tuple(ml_x.shape)} fl={tuple(fl_x.shape)}")

    input_dim = int(_flatten_features(_extract_features(ml_batch)).shape[-1])
    model = _build_ml_model(ml_config, input_dim)
    model.eval()
    with torch.no_grad():
        ml_loss = float(model.compute_loss(ml_batch).item())
        fl_loss = float(model.compute_loss((_extract_features(fl_batch), _extract_features(fl_batch), _extract_eval_labels(fl_batch))).item())
    print(f"Loss on ML batch: {ml_loss:.6f}")
    print(f"Loss on FL batch: {fl_loss:.6f}")

    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ml_model = copy.deepcopy(model)
    fl_model = copy.deepcopy(model)

    ml_opt = _build_ml_optimizer(ml_model, ml_config)
    fl_opt = _build_ml_optimizer(fl_model, ml_config)

    ml_step_loss = _run_ml_step(ml_model, ml_opt, ml_batch)
    fl_step_loss = _run_fl_step(fl_model, fl_opt, ml_batch, fl_config.fl.grad_clip_norm)

    delta_ml = _param_deltas(ml_model, base_state)
    delta_fl = _param_deltas(fl_model, base_state)

    ml_stats = _delta_stats(delta_ml)
    fl_stats = _delta_stats(delta_fl)
    print("Optimizer step stats:")
    print(f"  ML loss: {ml_step_loss:.6f} | delta_norm={ml_stats['delta_norm']:.6f} mean_abs={ml_stats['delta_mean_abs']:.6f}")
    print(f"  FL loss: {fl_step_loss:.6f} | delta_norm={fl_stats['delta_norm']:.6f} mean_abs={fl_stats['delta_mean_abs']:.6f}")

    delta_diff = {k: delta_ml[k] - delta_fl[k] for k in delta_ml.keys()}
    diff_stats = _delta_stats(delta_diff)
    print(
        "Delta difference (ML - FL): "
        f"norm={diff_stats['delta_norm']:.6f}, mean_abs={diff_stats['delta_mean_abs']:.6f}, max_abs={diff_stats['delta_max_abs']:.6f}"
    )
    top_diffs = _top_param_diffs(delta_ml, delta_fl, top_k=5)
    print("Top parameter delta diffs:")
    for name, value in top_diffs:
        print(f"  {name}: {value:.6f}")


if __name__ == "__main__":
    main()
