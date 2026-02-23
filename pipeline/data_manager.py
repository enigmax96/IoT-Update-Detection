"""Data preparation utilities for the FL experiment tool.

Responsibilities:
- Discover upstream train files (ML-Pipeline) and distribute them to clients (round-robin by file
  or row-chunking when only one file).
- Stage a single global test set for server-side evaluation.
- Optional label-flip poisoning on client train splits.
- Synthetic fallback when no train data is available.
- Materialize per-client train data under run_dir/data_splits/client_<id>/ and
  optional global_test.*.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .config import DataConfig, ExperimentConfig

# Columns to drop from features to mirror ML pipeline defaults.
DEFAULT_DROP_COLUMNS = {"deviceid", "flowid", "windowid", "window_label"}


class DataError(Exception):
    """Raised when data preparation fails."""


def discover_device_files(directory: Path, pattern: str) -> List[Path]:
    """Return sorted list of files matching the pattern in a directory."""
    files = sorted(directory.glob(pattern))
    return [f for f in files if f.is_file()]


def round_robin_assign(devices: Sequence[Path], num_clients: int) -> Dict[int, List[Path]]:
    """Evenly assign device files to clients via round-robin."""
    assignments: Dict[int, List[Path]] = {i: [] for i in range(num_clients)}
    for idx, device in enumerate(devices):
        client_id = idx % num_clients
        assignments[client_id].append(device)
    return assignments


def _load_device_file(path: Path, label_column: str) -> pd.DataFrame:
    """Load a single device file (CSV, CSV.GZ, or Parquet) into a DataFrame."""
    if pd is None:
        raise DataError("pandas is required for loading device files.")
    suffixes = path.suffixes  # captures multi-part like .csv.gz
    try:
        if suffixes[-1].lower() == ".gz" and len(suffixes) >= 2 and suffixes[-2].lower() == ".csv":
            df = pd.read_csv(path, compression="infer")
        elif suffixes[-1].lower() == ".csv":
            df = pd.read_csv(path)
        elif suffixes[-1].lower() in (".parquet", ".pq"):
            df = pd.read_parquet(path)
        else:
            raise DataError(f"Unsupported file extension for {path}")
    except Exception as exc:
        raise DataError(f"Failed to load {path}: {exc}") from exc
    if label_column not in df.columns:
        raise DataError(f"Label column '{label_column}' missing in {path}")
    return df


def _infer_feature_columns(df: pd.DataFrame, label_column: str, explicit: Optional[List[str]], drop_columns: List[str]) -> List[str]:
    if explicit:
        explicit = [c for c in explicit if c not in drop_columns and c != label_column]
        missing = [c for c in explicit if c not in df.columns]
        if missing:
            raise DataError(f"Missing feature columns {missing} in data.")
        return explicit
    drop_set = set(drop_columns) | {label_column}
    return [c for c in df.columns if c not in drop_set]


def _filter_feature_frame(df: pd.DataFrame, label_column: str, feature_columns: Optional[List[str]], drop_columns: List[str]) -> pd.DataFrame:
    """Return DataFrame with only selected feature columns plus label."""
    features = _infer_feature_columns(df, label_column, feature_columns, drop_columns)
    keep_cols = features + [label_column]
    return df[keep_cols]


def _split_evenly(df: pd.DataFrame, num_clients: int, seed: int, shuffle: bool) -> List[pd.DataFrame]:
    """Split a single DataFrame into nearly equal chunks for each client."""
    if shuffle:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    chunks = []
    n = len(df)
    base = n // num_clients
    remainder = n % num_clients
    start = 0
    for i in range(num_clients):
        extra = 1 if i < remainder else 0
        end = start + base + extra
        chunks.append(df.iloc[start:end])
        start = end
    return chunks


def _apply_poison(df: pd.DataFrame, label_column: str, flip_ratio: float, seed: int) -> pd.DataFrame:
    if flip_ratio <= 0:
        return df
    if np is None:
        raise DataError("numpy is required for poisoning operations.")
    df = df.copy()
    n = len(df)
    num_flip = int(flip_ratio * n)
    rng = np.random.default_rng(seed)
    flip_indices = rng.choice(n, size=num_flip, replace=False)
    # assumes binary labels 0/1
    df.loc[df.index[flip_indices], label_column] = 1 - df.loc[df.index[flip_indices], label_column]
    return df


def _write_split(split_df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        split_df.to_csv(path, index=False)
    elif path.suffix.lower() in (".parquet", ".pq"):
        split_df.to_parquet(path, index=False)
    else:
        raise DataError(f"Unsupported split output extension: {path.suffix}")


def _write_manifest(paths: Sequence[Path], path: Path) -> None:
    """Write a newline-delimited manifest of file paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in paths:
            f.write(str(p))
            f.write("\n")


def _materialize_client_train(base_dir: Path, client_id: int, train_df: pd.DataFrame, template_ext: str) -> None:
    client_dir = base_dir / f"client_{client_id}"
    _write_split(train_df, client_dir / f"train{template_ext}")


def _materialize_client_val(base_dir: Path, client_id: int, val_df: pd.DataFrame, template_ext: str) -> None:
    client_dir = base_dir / f"client_{client_id}"
    _write_split(val_df, client_dir / f"val{template_ext}")


def _split_train_val(
    df: pd.DataFrame,
    val_ratio: float,
    seed: int,
    label_column: str,
    stratify: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if val_ratio <= 0 or val_ratio >= 1:
        return df, pd.DataFrame(columns=df.columns)
    if stratify and label_column in df.columns:
        val_parts = []
        train_parts = []
        for label_value, group in df.groupby(label_column, dropna=False):
            if group.empty:
                continue
            n_val = int(round(len(group) * val_ratio))
            if len(group) > 0 and val_ratio > 0:
                n_val = max(1, n_val)
            n_val = min(n_val, len(group))
            val_group = group.sample(n=n_val, random_state=seed)
            train_group = group.drop(val_group.index)
            val_parts.append(val_group)
            train_parts.append(train_group)
        if val_parts:
            val_df = pd.concat(val_parts, ignore_index=True)
            train_df = pd.concat(train_parts, ignore_index=True)
            return train_df, val_df
    val_df = df.sample(frac=val_ratio, random_state=seed)
    train_df = df.drop(val_df.index).reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    return train_df, val_df


def generate_synthetic_device(num_features: int, samples: int, class_balance: float, seed: int, label_column: str) -> pd.DataFrame:
    if pd is None or np is None:
        raise DataError("pandas and numpy are required for synthetic data generation.")
    rng = np.random.default_rng(seed)
    labels = rng.binomial(1, class_balance, size=samples)
    features = rng.normal(loc=0.0, scale=1.0, size=(samples, num_features))
    df = pd.DataFrame(features, columns=[f"f{i}" for i in range(num_features)])
    df[label_column] = labels
    return df


def prepare_data_splits(cfg: ExperimentConfig, run_dir: Path) -> None:
    """
    Prepare per-client train splits under run_dir/data_splits and stage global test.

    - Uses upstream train data only for clients.
    - Keeps a single global test set (concatenated) for server-side evaluation.
    - If no train files and synthetic fallback is enabled, generates synthetic data.
    - If a single train file must be shared across clients, evenly chunks rows.
    - Writes per-client train splits and a global_test file.
    """
    if pd is None:
        raise DataError("pandas is required for data preparation.")
    data_cfg = cfg.data
    drop_columns = list(DEFAULT_DROP_COLUMNS | set(cfg.anomaly.columns_to_drop))

    train_files = discover_device_files(data_cfg.train_dir, data_cfg.train_pattern)
    use_synthetic = False
    if not train_files:
        if cfg.synthetic_fallback and cfg.synthetic_data.enabled:
            use_synthetic = True
            print(f"No train data found in {data_cfg.train_dir}, generating synthetic data.")
        else:
            raise DataError(f"No train files found in {data_cfg.train_dir}")

    # Decide output extension: use first train file or default to csv.
    out_ext = ".csv"
    template_columns: Optional[List[str]] = None
    if train_files:
        suffixes = train_files[0].suffixes
        if suffixes[-1].lower() in (".parquet", ".pq"):
            out_ext = ".parquet"
        else:
            out_ext = ".csv"

    data_splits_dir = run_dir / "data_splits"
    rng_seed = data_cfg.split_seed
    augment_val = cfg.anomaly.augment_val_from_test and data_cfg.global_test_dir and data_cfg.global_test_pattern
    device_test_map: Dict[int, List[Path]] = {}
    if augment_val:
        test_files = discover_device_files(data_cfg.global_test_dir, data_cfg.global_test_pattern)
        for t in test_files:
            dev_id = _extract_device_id(t)
            if dev_id is None:
                continue
            device_test_map.setdefault(dev_id, []).append(t)

    if use_synthetic:
        syn_cfg = cfg.synthetic_data
        for client_id in range(cfg.clients.num_clients):
            client_devices = list(range(client_id, syn_cfg.num_devices, cfg.clients.num_clients))
            frames = []
            for idx, _ in enumerate(client_devices):
                frame_seed = rng_seed + client_id * 1000 + idx
                frame = generate_synthetic_device(
                    num_features=syn_cfg.num_features,
                    samples=syn_cfg.samples_per_device,
                    class_balance=syn_cfg.class_balance,
                    seed=frame_seed,
                    label_column=data_cfg.label_column,
                )
                frames.append(frame)
            if not frames:
                continue
            client_df = pd.concat(frames, ignore_index=True)
            client_df = _filter_feature_frame(client_df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
            features = _infer_feature_columns(client_df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
            template_columns = features + [data_cfg.label_column]
            if cfg.clients.poison.enabled and client_id in cfg.clients.poison.client_ids:
                client_df = _apply_poison(client_df, data_cfg.label_column, cfg.clients.poison.flip_ratio, rng_seed)
            train_df, val_df = _split_train_val(
                client_df,
                cfg.anomaly.val_ratio if cfg.anomaly.enabled else 0.0,
                rng_seed + client_id,
                cfg.data.label_column,
                cfg.anomaly.stratify_val_split,
            )
            _materialize_client_train(data_splits_dir, client_id, train_df, out_ext)
            if not val_df.empty:
                _materialize_client_val(data_splits_dir, client_id, val_df, out_ext)
        # Ensure empty splits for clients without synthetic devices
        for client_id in range(cfg.clients.num_clients):
            client_dir = data_splits_dir / f"client_{client_id}"
            if not client_dir.exists():
                empty_cols = template_columns or [data_cfg.label_column]
                empty_df = pd.DataFrame(columns=empty_cols)
                print(f"No data assigned to client {client_id}, creating empty train split.")
                _materialize_client_train(data_splits_dir, client_id, empty_df, out_ext)
        _stage_global_test(cfg, run_dir, out_ext)
        return

    # Real data path
    # Real train data path
    if cfg.data.loader == "ml_stream":
        data_splits_dir.mkdir(parents=True, exist_ok=True)
        populated_clients = set()
        if len(train_files) >= cfg.clients.num_clients or len(train_files) > 1:
            assignments = round_robin_assign(train_files, cfg.clients.num_clients)
            for client_id, assigned in assignments.items():
                _write_manifest(assigned, data_splits_dir / f"client_{client_id}" / "train_files.txt")
                if assigned:
                    populated_clients.add(client_id)
        else:
            # Single file: fall back to pandas row chunking to avoid duplicating data.
            df = _load_device_file(train_files[0], data_cfg.label_column)
            df = _filter_feature_frame(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
            features = _infer_feature_columns(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
            template_columns = features + [data_cfg.label_column]
            chunks = _split_evenly(df, cfg.clients.num_clients, rng_seed, data_cfg.shuffle)
            for client_id, chunk in enumerate(chunks):
                if chunk.empty:
                    continue
                train_df, val_df = _split_train_val(
                    chunk,
                    cfg.anomaly.val_ratio if cfg.anomaly.enabled else 0.0,
                    rng_seed + client_id,
                    cfg.data.label_column,
                    cfg.anomaly.stratify_val_split,
                )
                _materialize_client_train(data_splits_dir, client_id, train_df, out_ext)
                if not val_df.empty:
                    _materialize_client_val(data_splits_dir, client_id, val_df, out_ext)
                populated_clients.add(client_id)

        for client_id in range(cfg.clients.num_clients):
            client_dir = data_splits_dir / f"client_{client_id}"
            if client_id in populated_clients:
                continue
            _write_manifest([], client_dir / "train_files.txt")
        _stage_global_test(cfg, run_dir, out_ext)
        return
    populated_clients = set()
    if len(train_files) >= cfg.clients.num_clients or len(train_files) > 1:
        # Device-level assignment
        assignments = round_robin_assign(train_files, cfg.clients.num_clients)
        for client_id, assigned in assignments.items():
            if not assigned:
                continue
            frames = []
            for path in assigned:
                try:
                    df = _load_device_file(path, data_cfg.label_column)
                except DataError as exc:
                    print(f"Skipping file {path}: {exc}")
                    continue
                df = _filter_feature_frame(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
                features = _infer_feature_columns(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
                template_columns = template_columns or (features + [data_cfg.label_column])
                frames.append(df)
            if not frames:
                continue
            client_df = pd.concat(frames, ignore_index=True)
            if cfg.clients.poison.enabled and client_id in cfg.clients.poison.client_ids:
                client_df = _apply_poison(client_df, data_cfg.label_column, cfg.clients.poison.flip_ratio, rng_seed)
            train_df, val_df = _split_train_val(
                client_df,
                cfg.anomaly.val_ratio if cfg.anomaly.enabled else 0.0,
                rng_seed + client_id,
                cfg.data.label_column,
                cfg.anomaly.stratify_val_split,
            )
            # Optionally augment val with per-device samples from test set
            if augment_val:
                aug_frames = []
                for path in assigned:
                    dev_id = _extract_device_id(path)
                    if dev_id is None or dev_id not in device_test_map:
                        continue
                    aug = _sample_device_test_rows(
                        device_test_map[dev_id],
                        data_cfg.label_column,
                        drop_columns,
                        cfg.anomaly.augment_val_fraction,
                        rng_seed + dev_id,
                    )
                    if not aug.empty:
                        aug_frames.append(aug)
                if aug_frames:
                    val_df = pd.concat([val_df] + aug_frames, ignore_index=True)
            _materialize_client_train(data_splits_dir, client_id, train_df, out_ext)
            if not val_df.empty:
                _materialize_client_val(data_splits_dir, client_id, val_df, out_ext)
            populated_clients.add(client_id)
    else:
        # Single train file: chunk rows across clients
        df = _load_device_file(train_files[0], data_cfg.label_column)
        df = _filter_feature_frame(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
        features = _infer_feature_columns(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
        template_columns = features + [data_cfg.label_column]
        chunks = _split_evenly(df, cfg.clients.num_clients, rng_seed, data_cfg.shuffle)
        for client_id, chunk in enumerate(chunks):
            if chunk.empty:
                continue
            if cfg.clients.poison.enabled and client_id in cfg.clients.poison.client_ids:
                chunk = _apply_poison(chunk, data_cfg.label_column, cfg.clients.poison.flip_ratio, rng_seed)
            train_df, val_df = _split_train_val(
                chunk,
                cfg.anomaly.val_ratio if cfg.anomaly.enabled else 0.0,
                rng_seed + client_id,
                cfg.data.label_column,
                cfg.anomaly.stratify_val_split,
            )
            _materialize_client_train(data_splits_dir, client_id, train_df, out_ext)
            if not val_df.empty:
                _materialize_client_val(data_splits_dir, client_id, val_df, out_ext)
            populated_clients.add(client_id)

    # Create empty train splits for clients that received no data
    for client_id in range(cfg.clients.num_clients):
        if client_id in populated_clients:
            continue
        empty_cols = template_columns or [data_cfg.label_column]
        empty_df = pd.DataFrame(columns=empty_cols)
        print(f"No data assigned to client {client_id}, creating empty train split.")
        _materialize_client_train(data_splits_dir, client_id, empty_df, out_ext)
        if cfg.anomaly.enabled and cfg.anomaly.val_ratio > 0:
            _materialize_client_val(data_splits_dir, client_id, pd.DataFrame(columns=empty_cols), out_ext)

    _stage_global_test(cfg, run_dir, out_ext)


def _stage_global_test(cfg: ExperimentConfig, run_dir: Path, out_ext: str) -> None:
    """Collect global test files (if provided) and write a single test file for server eval."""
    data_cfg = cfg.data
    if not data_cfg.global_test_dir or not data_cfg.global_test_pattern:
        return
    drop_columns = list(DEFAULT_DROP_COLUMNS | set(cfg.anomaly.columns_to_drop))
    test_files = discover_device_files(data_cfg.global_test_dir, data_cfg.global_test_pattern)
    if not test_files:
        print(f"No global test files found in {data_cfg.global_test_dir}")
        return
    frames = []
    family_frames: Dict[str, List[pd.DataFrame]] = defaultdict(list)
    for path in test_files:
        try:
            df = _load_device_file(path, data_cfg.label_column)
        except DataError as exc:
            print(f"Skipping global test file {path}: {exc}")
            continue
        df = _filter_feature_frame(df, data_cfg.label_column, data_cfg.feature_columns or None, drop_columns)
        frames.append(df)
        if data_cfg.stage_family_tests:
            family = _extract_family_from_name(path)
            if family:
                family_frames[family].append(df)
    if not frames:
        print("Global test: no frames to write.")
        return
    test_df = pd.concat(frames, ignore_index=True)
    out_path = run_dir / "data_splits" / f"global_test{out_ext}"
    _write_split(test_df, out_path)
    if data_cfg.stage_family_tests and family_frames:
        for family, dfs in family_frames.items():
            fam_df = pd.concat(dfs, ignore_index=True)
            fam_path = run_dir / "data_splits" / f"global_test_{family}{out_ext}"
            _write_split(fam_df, fam_path)


def _extract_family_from_name(path: Path) -> Optional[str]:
    """
    Extract malware family from filenames like:
    test-<id>-m-<family>_<variant>-... .parquet
    """
    stem = path.stem
    if "-m-" not in stem:
        return None
    after = stem.split("-m-", 1)[1]
    family = after.split("_", 1)[0]
    return family or None


def _extract_device_id(path: Path) -> Optional[int]:
    """
    Extract device id from filenames like:
    train-<id>-..., test-<id>-m-... .
    """
    parts = path.stem.split("-")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _sample_device_test_rows(
    paths: List[Path],
    label_column: str,
    drop_columns: List[str],
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Sample a fraction of rows (per label) from each test file for threshold val augmentation."""
    frames = []
    for idx, path in enumerate(paths):
        df = _load_device_file(path, label_column)
        df = _filter_feature_frame(df, label_column, None, drop_columns)
        if df.empty or fraction <= 0.0:
            continue
        # sample per label to keep anomalies present
        sampled_groups = []
        for _, g in df.groupby(label_column):
            if g.empty:
                continue
            sampled_groups.append(g.sample(frac=min(fraction, 1.0), random_state=seed + idx, replace=False))
        sampled = pd.concat(sampled_groups, ignore_index=True) if sampled_groups else pd.DataFrame(columns=df.columns)
        if not sampled.empty:
            frames.append(sampled)
    if not frames:
        return pd.DataFrame(columns=[label_column])
    return pd.concat(frames, ignore_index=True)
