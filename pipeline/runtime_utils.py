"""Shared runtime utilities for FL server and clients."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_ANOMALY_DROP_COLUMNS = {"deviceid", "flowid", "windowid", "window_label"}

def encode_state_dict(state_dict: Dict[str, torch.Tensor]) -> str:
    """Serialize a state_dict to base64 string."""
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def decode_state_dict(data: str) -> Dict[str, torch.Tensor]:
    """Deserialize a state_dict from base64 string."""
    raw = base64.b64decode(data.encode("utf-8"))
    buffer = io.BytesIO(raw)
    return torch.load(buffer, map_location="cpu")


def build_autoencoder(input_dim: int, hidden_dims: Optional[List[int]] = None, latent_dim: Optional[int] = None, dropout: float = 0.0) -> nn.Module:
    """Build a configurable tabular autoencoder."""
    from pipeline.models import TabularAutoencoder

    return TabularAutoencoder(input_dim=input_dim, hidden_dims=hidden_dims, latent_dim=latent_dim, dropout=dropout)




def infer_feature_dim(file_path: Path, label_column: str, drop_columns: Optional[List[str]] = None) -> int:
    """Infer feature dimension from a data file (csv/csv.gz/parquet) given a label column."""
    drop_columns = set(drop_columns or []).union(DEFAULT_ANOMALY_DROP_COLUMNS)
    suffixes = file_path.suffixes
    if suffixes[-1].lower() == ".gz" and len(suffixes) >= 2 and suffixes[-2].lower() == ".csv":
        df = pd.read_csv(file_path, compression="infer", nrows=1)
    elif suffixes[-1].lower() == ".csv":
        df = pd.read_csv(file_path, nrows=1)
    elif suffixes[-1].lower() in (".parquet", ".pq"):
        df = pd.read_parquet(file_path, columns=None)
        if len(df) > 1:
            df = df.head(1)
    else:
        raise ValueError(f"Unsupported data file type: {file_path}")
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' missing in {file_path}")
    feature_cols = [c for c in df.columns if c != label_column and c not in drop_columns]
    return len(feature_cols)


def infer_feature_dim_stream(file_path: Path, label_column: str, drop_columns: Optional[List[str]] = None) -> int:
    """Infer feature dimension using pyarrow numeric columns (ML-like)."""
    from pipeline.stream_dataset import infer_feature_cols

    cols = infer_feature_cols(file_path, label_column, drop_columns)
    return len(cols)




def fedavg(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Average a list of state_dicts (same keys)."""
    if not state_dicts:
        raise ValueError("fedavg requires at least one state_dict.")
    avg = {}
    for key in state_dicts[0].keys():
        tensors = [sd[key].float() for sd in state_dicts]
        stacked = torch.stack(tensors, dim=0)
        avg[key] = stacked.mean(dim=0)
    return avg


def fedavg_weighted(state_dicts: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    """Weighted average of state_dicts by provided weights (e.g., sample counts)."""
    if not state_dicts:
        raise ValueError("fedavg_weighted requires at least one state_dict.")
    if len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must have the same length.")
    total = sum(weights)
    if total <= 0:
        raise ValueError("Total weight must be positive for fedavg_weighted.")
    avg = {}
    for key in state_dicts[0].keys():
        tensors = [sd[key].float() * (w / total) for sd, w in zip(state_dicts, weights)]
        avg[key] = torch.stack(tensors, dim=0).sum(dim=0)
    return avg


def build_anomaly_dataloader(
    file_path: Path,
    label_column: str,
    batch_size: int,
    shuffle: bool,
    drop_columns: Optional[List[str]] = None,
) -> DataLoader:
    """Create a DataLoader returning (features, labels) with optional column drops."""
    drop_columns = set(drop_columns or []).union(DEFAULT_ANOMALY_DROP_COLUMNS)
    suffixes = file_path.suffixes
    if suffixes[-1].lower() == ".gz" and len(suffixes) >= 2 and suffixes[-2].lower() == ".csv":
        df = pd.read_csv(file_path, compression="infer")
    elif suffixes[-1].lower() == ".csv":
        df = pd.read_csv(file_path)
    elif suffixes[-1].lower() in (".parquet", ".pq"):
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported data file type: {file_path}")
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' missing in {file_path}")
    feature_cols = [c for c in df.columns if c != label_column and c not in drop_columns]
    features = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    labels = torch.tensor(df[label_column].to_numpy(dtype=np.float32))
    dataset = TensorDataset(features, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _split_weights(validation_split: float, mode: str) -> Tuple[Optional[List[float]], Optional[int]]:
    if validation_split <= 0:
        return None, None
    w1 = float(validation_split)
    w0 = 1.0 - w1
    w2 = 0.0
    weights = [w0, w1, w2]
    if mode == "train":
        return weights, 0
    if mode == "val":
        return weights, 1
    return None, None


def build_stream_dataloader(
    files: Iterable[Path],
    label_column: str,
    batch_size: int,
    shuffle: bool,
    drop_columns: Optional[List[str]] = None,
    val_ratio: float = 0.0,
    mode: str = "train",
    seed: int = 0,
) -> DataLoader:
    """Build a streaming dataloader (pyarrow) aligned with ML pipeline."""
    from pipeline.stream_dataset import InterleaveDataset, ParquetStream

    file_list = list(files)
    if not file_list:
        raise ValueError("No files provided for streaming dataloader.")
    weights, target_idx = _split_weights(val_ratio, mode)
    datasets = [
        ParquetStream(
            files=[path],
            label_column=label_column,
            drop_columns=drop_columns,
            eval_mode=(mode in ("val", "eval")),
            weights=weights,
            target_idx=target_idx,
        )
        for path in file_list
    ]
    dataset = InterleaveDataset(datasets=datasets, shuffle=shuffle, seed=seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
    )


def binarize_labels(labels: torch.Tensor, cutoff: float, mode: str = "contains") -> torch.Tensor:
    if mode == "contains":
        return (labels > 0).long()
    return (labels > cutoff).long()


def reconstruction_errors(model: nn.Module, dataloader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return concatenated reconstruction errors and labels."""
    model.eval()
    errs = []
    labels = []
    criterion = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            recon = model(xb)
            err = criterion(recon, xb).mean(dim=1)
            errs.append(err.cpu())
            labels.append(yb.cpu())
    if not errs:
        return torch.tensor([]), torch.tensor([])
    return torch.cat(errs, dim=0), torch.cat(labels, dim=0)


def pick_threshold(errors: torch.Tensor, labels: torch.Tensor, target_fpr: float, cutoff: float, mode: str = "contains") -> float:
    """Select threshold achieving target FPR on binarized labels; fallback to percentile if no negatives."""
    if errors.numel() == 0:
        return float("inf")
    binary = binarize_labels(labels, cutoff, mode=mode)
    negatives = errors[binary == 0]
    if negatives.numel() == 0:
        return errors.quantile(0.99).item()
    # threshold such that FPR ~ target: take quantile of negative errors
    q = min(max(target_fpr, 0.0), 1.0)
    return torch.quantile(negatives, 1.0 - q).item()


def compute_roc_thresholds(
    errors: torch.Tensor,
    labels: torch.Tensor,
    min_tpr: float,
    max_fpr: float,
    cutoff: float,
    mode: str = "contains",
) -> Dict[str, float]:
    """Compute balanced/high_tpr/low_fpr thresholds using ROC; falls back to {} when not computable."""
    from sklearn import metrics

    if errors.numel() == 0:
        return {}
    y_true = binarize_labels(labels, cutoff, mode=mode).numpy()
    scores = errors.numpy()
    if len(np.unique(y_true)) < 2:
        return {}

    fpr, tpr, thresholds = metrics.roc_curve(y_true, scores)
    thresholds = np.asarray(thresholds)

    # Balanced via Youden's J
    j_scores = tpr - fpr
    balanced_thr = thresholds[np.argmax(j_scores)] if thresholds.size else None

    # High TPR (>= min_tpr)
    valid_tpr = np.where(tpr >= min_tpr)[0]
    high_tpr_thr = thresholds[valid_tpr[-1]] if valid_tpr.size else (thresholds[-1] if thresholds.size else None)

    # Low FPR (<= max_fpr)
    valid_fpr = np.where(fpr <= max_fpr)[0]
    low_fpr_thr = thresholds[valid_fpr[0]] if valid_fpr.size else (np.max(scores) + 1e-6)

    out = {}
    clamp_notes = []
    if balanced_thr is not None:
        if np.isnan(balanced_thr) or np.isinf(balanced_thr):
            clamp_notes.append("balanced")
            balanced_thr = np.median(scores)
        out["balanced"] = float(balanced_thr)
    if high_tpr_thr is not None:
        if np.isnan(high_tpr_thr) or np.isinf(high_tpr_thr):
            clamp_notes.append("high_tpr")
            high_tpr_thr = np.min(scores)
        out["high_tpr"] = float(high_tpr_thr)
    if low_fpr_thr is not None:
        if np.isnan(low_fpr_thr) or np.isinf(low_fpr_thr):
            clamp_notes.append("low_fpr")
            low_fpr_thr = np.max(scores)
        out["low_fpr"] = float(low_fpr_thr)
    if clamp_notes:
        print(f"[thresholds] clamped invalid ROC thresholds: {', '.join(sorted(set(clamp_notes)))}")
    return out


def anomaly_metrics(
    errors: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
    cutoff: float,
    mode: str = "contains",
) -> Dict[str, float]:
    """Compute AUROC/AUPR/TPR/FPR and confusion-derived metrics for anomaly detection."""
    from sklearn import metrics

    if errors.numel() == 0:
        return {
            "auroc": 0.0,
            "aupr": 0.0,
            "tpr": 0.0,
            "fpr": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }
    y_true = binarize_labels(labels, cutoff, mode=mode).numpy()
    scores = errors.numpy()
    unique_classes = np.unique(y_true)
    if unique_classes.size < 2:
        auroc = None
        aupr = None
    else:
        try:
            auroc = metrics.roc_auc_score(y_true, scores)
        except ValueError:
            auroc = None
        try:
            aupr = metrics.average_precision_score(y_true, scores)
        except ValueError:
            aupr = None
    preds = (scores > threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0.0
    return {
        "auroc": auroc,
        "aupr": aupr,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
