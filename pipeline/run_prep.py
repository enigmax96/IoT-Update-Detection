"""Utilities for preparing a run directory and setting seeds.

Creates a timestamped run folder with standard subdirectories and writes a copy
of the resolved config plus seed info. data_manager populates `data_splits/`
after this step.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import random
from pathlib import Path
from typing import Any, Dict

import yaml
import numpy as np
import torch
from .config import ExperimentConfig


def set_global_seeds(seed: int) -> Dict[str, Any]:
    """Set seeds for reproducibility across common libs."""
    seeds = {"python": seed}
    random.seed(seed)
    try:
        np.random.seed(seed)
        seeds["numpy"] = seed
    except ImportError:
        seeds["numpy"] = None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeds["torch"] = seed
    except ImportError:
        seeds["torch"] = None
    return seeds


def _dataclass_to_dict(obj: Any) -> Any:
    """Recursively convert dataclasses to plain dicts and Paths to strings."""
    if dataclasses.is_dataclass(obj):
        return {k: _dataclass_to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dataclass_to_dict(v) for v in obj]
    return obj


def _unique_run_dir(output_root: Path, name: str) -> Path:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / f"run_{timestamp}_{name}"


def prepare_run_directory(cfg: ExperimentConfig, seeds: Dict[str, Any]) -> Path:
    """
    Create a run directory with standard subfolders and write config + seeds.

    Returns the created run directory path.
    """
    run_dir = _unique_run_dir(cfg.output_root, cfg.name)
    subdirs = ["logs", "metrics", "artifacts", "data_splits", "compose"]
    run_dir.mkdir(parents=True, exist_ok=False)
    for sub in subdirs:
        (run_dir / sub).mkdir(exist_ok=True)
    (run_dir / "run_id.txt").write_text(run_dir.name + "\n")

    # Write resolved config copy in the same shape expected by load_config
    resolved_cfg = {
        "experiment": {
            "name": cfg.name,
            "seed": cfg.seed,
            "output_root": str(cfg.output_root),
            "synthetic_fallback": cfg.synthetic_fallback,
            "runtime_analysis": cfg.runtime_analysis,
        },
        "data": _dataclass_to_dict(cfg.data),
        "clients": _dataclass_to_dict(cfg.clients),
        "fl": _dataclass_to_dict(cfg.fl),
        "model": _dataclass_to_dict(cfg.model),
        "orchestration": _dataclass_to_dict(cfg.orchestration),
        "artifacts": _dataclass_to_dict(cfg.artifacts),
        "synthetic_data": _dataclass_to_dict(cfg.synthetic_data),
        "anomaly": _dataclass_to_dict(cfg.anomaly),
        "comparison": _dataclass_to_dict(cfg.comparison),
        "early_stopping": _dataclass_to_dict(cfg.early_stopping),
        "update_detection": _dataclass_to_dict(cfg.update_detection),
    }
    with (run_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False)

    # Write seeds info
    with (run_dir / "seeds.yaml").open("w") as f:
        yaml.safe_dump(seeds, f, sort_keys=False)

    return run_dir
