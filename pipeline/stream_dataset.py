"""Streaming Parquet datasets aligned with ML pipeline behavior."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset

try:
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - optional dependency
    pa = None
    ds = None
    pq = None


DEFAULT_EXCLUDE_COLS = {"label", "window_label", "flowid", "deviceid", "windowid"}


def _require_pyarrow() -> None:
    if pa is None or ds is None or pq is None:
        raise ImportError(
            "pyarrow is required for data.loader='ml_stream'. Please install pyarrow in the runtime environment."
        )


def infer_feature_cols(sample_file: Path, label_column: str, drop_columns: Optional[List[str]] = None) -> List[str]:
    """Infer numeric feature columns from Parquet schema, mirroring ML pipeline."""
    _require_pyarrow()
    drop = set(drop_columns or [])
    drop.add(label_column)
    drop |= DEFAULT_EXCLUDE_COLS
    schema = pq.ParquetFile(sample_file).schema_arrow
    cols: List[str] = []
    for name in schema.names:
        if name in drop:
            continue
        field = schema.field(name)
        if pa.types.is_integer(field.type) or pa.types.is_floating(field.type) or pa.types.is_decimal(field.type):
            cols.append(name)
    if not cols:
        raise RuntimeError(f"No numeric feature columns detected in {sample_file}.")
    return cols


class InterleaveDataset(IterableDataset):
    """Interleave child IterableDatasets with optional shuffle."""

    def __init__(self, datasets: List[IterableDataset], seed: int, shuffle: bool = False):
        if not datasets:
            raise ValueError("datasets must contain at least one IterableDataset.")
        self.datasets = datasets
        self.shuffle = shuffle
        self.base_seed = seed

    def __iter__(self) -> Iterator:
        worker = torch.utils.data.get_worker_info()
        if self.shuffle:
            rng = np.random.default_rng(self.base_seed + (worker.id if worker else 0))
            pick = lambda alive: int(rng.choice(alive))
        else:
            pick = lambda alive: alive[0]

        iters = [iter(d) for d in self.datasets]
        alive = list(range(len(iters)))
        while alive:
            idx = pick(alive)
            try:
                yield next(iters[idx])
            except StopIteration:
                alive.remove(idx)

    def __len__(self):
        return sum(len(d) for d in self.datasets)


class ParquetStream(IterableDataset):
    """Stream rows from a list of Parquet files with optional weighted splitting."""

    def __init__(
        self,
        files: List[Path],
        label_column: str,
        drop_columns: Optional[List[str]] = None,
        eval_mode: bool = False,
        weights: Optional[List[float]] = None,
        target_idx: Optional[int] = None,
    ):
        _require_pyarrow()
        if not files:
            raise ValueError("files must contain at least one Parquet file.")
        self.files = files
        self.label_column = label_column
        self.drop_columns = drop_columns or []
        self.eval_mode = eval_mode
        self.weights = weights
        self.target_idx = target_idx
        self._len_cached = None

        if (weights is None) != (target_idx is None):
            raise ValueError("weights and target_idx must be provided together.")

        self.feature_cols = infer_feature_cols(self.files[0], label_column, self.drop_columns)
        self._arrow_dataset = ds.dataset(self.files, format="parquet")
        self._batch_rows = 1024

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        label_col = [self.label_column] if self.eval_mode else []
        requested_cols = self.feature_cols + label_col

        if self.weights is not None:
            acc = [0.0] * len(self.weights)

        for frag in self._arrow_dataset.get_fragments():
            scanner = frag.scanner(columns=requested_cols, batch_size=self._batch_rows)
            for batch in scanner.to_batches():
                feat_mat = np.column_stack(
                    [batch.column(c).to_numpy(zero_copy_only=False).astype(np.float32, copy=False) for c in self.feature_cols]
                )
                if self.eval_mode:
                    labels = batch.column(self.label_column).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                for i in range(len(batch)):
                    if self.weights is not None:
                        for w_i in range(len(self.weights)):
                            acc[w_i] += self.weights[w_i]
                        idx = max(range(len(self.weights)), key=lambda k: acc[k])
                        acc[idx] -= 1.0
                        if idx != self.target_idx:
                            continue
                    xb = torch.from_numpy(feat_mat[i])
                    yb = torch.tensor(labels[i], dtype=torch.float32) if self.eval_mode else torch.tensor(-1.0)
                    yield xb, yb

    def __len__(self):
        if self._len_cached is None:
            total_rows = sum(frag.count_rows() for frag in self._arrow_dataset.get_fragments())
            if self.weights is not None and self.target_idx is not None:
                self._len_cached = int(total_rows * self.weights[self.target_idx])
            else:
                self._len_cached = total_rows
        return self._len_cached
