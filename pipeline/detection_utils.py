"""Utilities for update-detection data handling and timestamp synthesis."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    import pandas as pd
except Exception:  # pragma: no cover - optional dependency
    pd = None

from pipeline.config import ExperimentConfig
from pipeline.data_manager import discover_device_files, round_robin_assign, _extract_device_id, _load_device_file
from pipeline.runtime_utils import DEFAULT_ANOMALY_DROP_COLUMNS, build_stream_dataloader


def _device_ids_from_paths(paths: List[Path]) -> List[int]:
    device_ids: List[int] = []
    for path in paths:
        dev_id = _extract_device_id(path)
        if dev_id is None:
            continue
        if dev_id not in device_ids:
            device_ids.append(dev_id)
    return device_ids


def build_detection_file_sets(cfg: ExperimentConfig, run_dir: Path, client_id: int) -> Tuple[List[Path], List[Path], List[int]]:
    """Return (normal_files, update_files, device_ids) for a client."""
    det_cfg = cfg.update_detection
    normal_all = discover_device_files(det_cfg.data.normal_dir, det_cfg.data.normal_pattern)
    update_all = discover_device_files(det_cfg.data.update_dir, det_cfg.data.update_pattern)
    assignments = round_robin_assign(normal_all, cfg.clients.num_clients) if normal_all else {}

    device_ids: List[int] = []
    manifest = run_dir / "data_splits" / f"client_{client_id}" / "train_files.txt"
    if manifest.exists():
        manifest_files = [Path(line.strip()) for line in manifest.read_text().splitlines() if line.strip()]
        device_ids = _device_ids_from_paths(manifest_files)

    if device_ids:
        normal_files = [p for p in normal_all if _extract_device_id(p) in device_ids]
    else:
        normal_files = assignments.get(client_id, [])
        device_ids = _device_ids_from_paths(normal_files)

    if device_ids:
        update_files = [p for p in update_all if _extract_device_id(p) in device_ids]
    else:
        update_files = []

    return normal_files, update_files, device_ids


def _build_pandas_loader(
    files: List[Path],
    label_column: str,
    batch_size: int,
    drop_columns: Optional[List[str]] = None,
) -> DataLoader:
    if pd is None:
        raise RuntimeError("pandas is required for update detection with data.loader='pandas'.")
    if not files:
        raise ValueError("No files available to build detection dataloader.")
    drop = set(drop_columns or []).union(DEFAULT_ANOMALY_DROP_COLUMNS)
    frames = []
    for path in files:
        df = _load_device_file(path, label_column)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' missing in detection data.")
    feature_cols = [c for c in df.columns if c != label_column and c not in drop]
    features = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    labels = torch.tensor(df[label_column].to_numpy(dtype=np.float32))
    dataset = TensorDataset(features, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def build_detection_loaders(
    cfg: ExperimentConfig,
    normal_files: List[Path],
    update_files: List[Path],
) -> Tuple[DataLoader, Optional[DataLoader]]:
    det_cfg = cfg.update_detection
    batch_size = det_cfg.batch_size or cfg.fl.batch_size
    label_column = det_cfg.data.label_column or cfg.data.label_column
    drop_columns = cfg.anomaly.columns_to_drop
    if det_cfg.data.loader == "ml_stream":
        normal_loader = build_stream_dataloader(
            normal_files,
            label_column,
            batch_size=batch_size,
            shuffle=True,
            drop_columns=drop_columns,
            val_ratio=0.0,
            mode="train",
            seed=cfg.seed,
        )
        update_loader = None
        if update_files:
            update_loader = build_stream_dataloader(
                update_files,
                label_column,
                batch_size=batch_size,
                shuffle=True,
                drop_columns=drop_columns,
                val_ratio=0.0,
                mode="train",
                seed=cfg.seed + 1,
            )
        return normal_loader, update_loader

    normal_loader = _build_pandas_loader(normal_files, label_column, batch_size, drop_columns)
    update_loader = _build_pandas_loader(update_files, label_column, batch_size, drop_columns) if update_files else None
    return normal_loader, update_loader


def synthesize_round_window(base_date: str, round_idx: int, round_duration_sec: int) -> Tuple[str, str]:
    """Return (ts_min, ts_max) ISO timestamps for a detection round."""
    base = dt.datetime.combine(dt.date.fromisoformat(base_date), dt.time(0, 0, 0))
    start = base + dt.timedelta(seconds=round_idx * round_duration_sec)
    end = start + dt.timedelta(seconds=round_duration_sec)
    return start.isoformat(), end.isoformat()
