"""FL server runtime using Flask and REST (HTTP/JSON)."""

from __future__ import annotations

import argparse
import json
import threading
import time
import datetime as dt
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from flask import Flask, jsonify, request
import torch
import logging
import numpy as np

from pipeline.config import ConfigError, ExperimentConfig, load_config
from pipeline.data_manager import discover_device_files, _extract_device_id
from pipeline.runtime_utils import (
    decode_state_dict,
    encode_state_dict,
    fedavg_weighted,
    build_autoencoder,
    build_anomaly_dataloader,
    build_stream_dataloader,
    infer_feature_dim,
    infer_feature_dim_stream,
    reconstruction_errors,
    pick_threshold,
    compute_roc_thresholds,
    anomaly_metrics,
    binarize_labels,
)
from pipeline.runtime_metrics import RuntimeLogger
from pipeline.gpt_lookup import run_gpt_lookup


app = Flask(__name__)


def _normalize_iso_date(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        try:
            return dt.date.fromisoformat(text).isoformat()
        except ValueError:
            return None


def _normalize_server_optimizer_cfg(raw) -> Dict[str, float | str]:
    if raw is None or raw == {}:
        return {"type": "fedavg"}
    if isinstance(raw, str):
        return {"type": raw}
    if isinstance(raw, dict):
        return {"type": raw.get("type", "fedavg"), **{k: v for k, v in raw.items() if k != "type"}}
    return {"type": "fedavg"}


def _load_threshold_from_metrics(metrics_path: Path, threshold_variant: str) -> Optional[float]:
    try:
        lines = [ln for ln in metrics_path.read_text().splitlines() if ln.strip()]
    except Exception:
        return None
    if not lines:
        return None
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    if not records:
        return None
    best_record = None
    for record in records:
        es = record.get("early_stopping") or {}
        best_round = es.get("best_round")
        if best_round is not None and record.get("round") == best_round:
            best_record = record
            break
    if best_record is None:
        best_record = records[-1]
    thresholds = best_record.get("thresholds") or {}
    if threshold_variant in thresholds:
        return thresholds[threshold_variant]
    return best_record.get("threshold")


class ServerState:
    def __init__(self, cfg: ExperimentConfig, run_dir: Path):
        self.cfg = cfg
        self.run_dir = run_dir
        self.runtime = RuntimeLogger(run_dir, role="server", enabled=cfg.runtime_analysis)
        inferred_dim = self._infer_input_dim(run_dir, cfg.data.label_column)
        if inferred_dim and inferred_dim != cfg.model.input_dim:
            self._init_logger(run_dir / "logs" / "server.log").info(
                "Inferred input_dim=%s differs from config input_dim=%s, using inferred value.",
                inferred_dim,
                cfg.model.input_dim,
            )
        use_dim = inferred_dim or cfg.model.input_dim
        self.global_model: torch.nn.Module = build_autoencoder(
            use_dim,
            hidden_dims=cfg.model.ae_hidden_dims,
            latent_dim=cfg.model.ae_latent_dim,
            dropout=cfg.model.ae_dropout,
        )
        self.global_state = self.global_model.state_dict()
        self.current_round: int = 0
        self.updates: Dict[int, Dict[str, torch.Tensor]] = {}
        self.lock = threading.Lock()
        self.metrics_log = (run_dir / "metrics" / "server.jsonl")
        self.metrics_log.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = run_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.global_test_loader = self._load_global_test(run_dir)
        self.val_loaders = self._load_val_loaders(run_dir)
        self.logger = self._init_logger(run_dir / "logs" / "server.log")
        self.shutdown_scheduled = False
        self.threshold = None
        self.stop_requested = False
        self.best_metric = None
        self.best_round = None
        self.best_state = None
        self.best_threshold = None
        self.no_improve_rounds = 0
        self.server_opt_cfg = _normalize_server_optimizer_cfg(cfg.fl.server_optimizer)
        self.server_opt_type = str(self.server_opt_cfg.get("type", "fedavg")).lower()
        self.server_lr = float(self.server_opt_cfg.get("lr", 1.0))
        self.server_momentum = float(self.server_opt_cfg.get("momentum", 0.9))
        self.server_beta1 = float(self.server_opt_cfg.get("beta1", 0.9))
        self.server_beta2 = float(self.server_opt_cfg.get("beta2", 0.999))
        self.server_eps = float(self.server_opt_cfg.get("eps", 1e-8))
        self.server_velocity: Dict[str, torch.Tensor] = {}
        self.server_adam_m: Dict[str, torch.Tensor] = {}
        self.server_adam_v: Dict[str, torch.Tensor] = {}
        self.server_adam_t: int = 0
        self.early_stopping_active = (
            self.cfg.early_stopping.enabled and self.cfg.fl.rounds >= self.cfg.early_stopping.min_rounds
        )
        if not self.early_stopping_active and self.cfg.early_stopping.enabled:
            self.logger.info(
                "Early stopping disabled for this run: fl.rounds=%s < min_rounds=%s",
                self.cfg.fl.rounds,
                self.cfg.early_stopping.min_rounds,
            )
        self.phase: str = "train"
        self.detection_round: int = 0
        self.detection_reports: Dict[int, Dict[str, Any]] = {}
        self.active_clients: Set[int] = set(range(self.cfg.clients.num_clients))
        self.detection_stop_requested: bool = False
        self.detection_shutdown_scheduled: bool = False
        self.detection_threshold: Optional[float] = None
        self.detection_log = run_dir / "metrics" / "detection_server.jsonl"
        self.detection_client_log = run_dir / "metrics" / "detection_clients.jsonl"
        self.gpt_log = run_dir / "metrics" / "detection_gpt_requests.jsonl"
        self.gpt_result_log = run_dir / "metrics" / "detection_gpt_results.jsonl"
        self.gpt_result_text_log = run_dir / "metrics" / "detection_gpt_results.txt"
        self.detection_type_history: Dict[str, List[Dict[str, Any]]] = {}
        self.client_device_type: Dict[int, str] = {}
        self.gpt_first_trigger_rounds: Dict[str, int] = {}
        self.vendor_device_ids: Dict[str, Set[int]] = {}
        self.gpt_lookup_completed: bool = False
        if self.cfg.update_detection.detection_only.enabled:
            self.init_detection_only()
        self.runtime.log_instant("server_start", phase="startup")

    def start_detection_phase(self) -> None:
        if not self.cfg.update_detection.enabled:
            return
        if self.phase == "detect":
            return
        self.phase = "detect"
        self.detection_round = 0
        self.detection_reports.clear()
        self.active_clients = set(range(self.cfg.clients.num_clients))
        self.detection_stop_requested = False
        self.detection_type_history.clear()
        self.client_device_type.clear()
        self.gpt_first_trigger_rounds.clear()
        self.vendor_device_ids.clear()
        self.gpt_lookup_completed = False
        if self.cfg.update_detection.use_best_model and self.best_state is not None:
            self.global_state = {k: v.clone() for k, v in self.best_state.items()}
            self.global_model.load_state_dict(self.global_state)
        self.detection_threshold = self.best_threshold if self.best_threshold is not None else self.threshold
        self.stop_requested = False
        self.logger.info(
            "Starting update detection phase (threshold=%s, use_best_model=%s, clients=%s).",
            self.detection_threshold,
            self.cfg.update_detection.use_best_model,
            len(self.active_clients),
        )

    def load_model_from_path(self, path: Path) -> None:
        from pipeline.models import TabularAutoencoder

        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals([TabularAutoencoder]):
                obj = torch.load(path, map_location="cpu", weights_only=False)
        else:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.nn.Module):
            self.global_model = obj
            self.global_state = obj.state_dict()
            return
        if isinstance(obj, dict):
            self.global_model.load_state_dict(obj)
            self.global_state = self.global_model.state_dict()
            return
        raise ValueError(f"Unsupported model format at {path}")

    def init_detection_only(self) -> None:
        det_only = self.cfg.update_detection.detection_only
        self.load_model_from_path(det_only.model_path)
        threshold = det_only.threshold_override
        if threshold is None and det_only.metrics_path is not None:
            threshold = _load_threshold_from_metrics(det_only.metrics_path, self.cfg.update_detection.threshold_variant)
        if threshold is None:
            raise ValueError("No detection threshold available for detection_only mode.")
        self.detection_threshold = float(threshold)
        self.threshold = self.detection_threshold
        self.phase = "detect"
        self.detection_round = 0
        self.detection_reports.clear()
        self.active_clients = set(range(self.cfg.clients.num_clients))
        self.detection_stop_requested = False
        self.detection_type_history.clear()
        self.client_device_type.clear()
        self.gpt_first_trigger_rounds.clear()
        self.vendor_device_ids.clear()
        self.gpt_lookup_completed = False
        self.stop_requested = False
        self.logger.info(
            "Detection-only mode enabled (threshold=%s, clients=%s).",
            self.detection_threshold,
            len(self.active_clients),
        )

    def _append_detection_log(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(payload) + "\n")

    def _append_detection_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(text)

    def log_detection_client(self, payload: Dict[str, Any]) -> None:
        self._append_detection_log(self.detection_client_log, payload)

    def log_detection_server(self, payload: Dict[str, Any]) -> None:
        self._append_detection_log(self.detection_log, payload)

    def log_gpt_request(self, payload: Dict[str, Any]) -> None:
        self._append_detection_log(self.gpt_log, payload)

    def log_gpt_result(self, payload: Dict[str, Any]) -> None:
        self._append_detection_log(self.gpt_result_log, payload)
        assessment = (payload.get("assessment") or "").strip()
        if not assessment:
            assessment = "STATUS: UNCERTAIN\nNo assessment text.\nSOURCES:"
        self._append_detection_text(self.gpt_result_text_log, assessment + "\n\n")

    def _resolve_client_device_type(self, client_id: int, device_ids: List[int]) -> str:
        if client_id in self.client_device_type:
            return self.client_device_type[client_id]
        vendors: List[str] = []
        for dev_id in device_ids:
            info = self.cfg.update_detection.vendor_map.get(int(dev_id))
            if info:
                vendors.append(info.vendor)
        if not vendors:
            vendor = "unknown"
        else:
            counts = Counter(vendors)
            vendor = counts.most_common(1)[0][0]
            if len(counts) > 1:
                self.logger.warning(
                    "Client %s mapped to multiple vendors %s; using %s.",
                    client_id,
                    dict(counts),
                    vendor,
                )
        self.client_device_type[client_id] = vendor
        return vendor

    def _update_vendor_device_ids(self, device_ids: List[int]) -> None:
        for dev_id in device_ids:
            info = self.cfg.update_detection.vendor_map.get(int(dev_id))
            vendor = info.vendor if info else "unknown"
            self.vendor_device_ids.setdefault(vendor, set()).add(int(dev_id))

    def _is_client_anomalous(self, rec: Dict[str, Any]) -> bool:
        min_rate = float(self.cfg.update_detection.min_anomaly_rate or 0.0)
        num_samples = int(rec.get("num_samples") or 0)
        num_anomalies = int(rec.get("num_anomalies") or 0)
        rate = rec.get("anomaly_rate")
        if rate is None:
            rate = num_anomalies / float(num_samples) if num_samples > 0 else 0.0
        if min_rate <= 0.0:
            return num_anomalies > 0
        return rate is not None and rate >= min_rate

    def _check_gpt_trigger(self, vendor: str) -> bool:
        cfg = self.cfg.update_detection.gpt_lookup
        if not cfg.enabled:
            return False
        if vendor in self.gpt_first_trigger_rounds:
            return False
        history = self.detection_type_history.get(vendor, [])
        if len(history) < cfg.window_rounds:
            return False
        window = history[-cfg.window_rounds :]
        avg_ratio = sum(r["anomaly_ratio"] for r in window) / float(cfg.window_rounds)
        min_active = self.cfg.update_detection.min_active_clients
        if min_active is not None and window[-1]["active_clients"] < min_active:
            return False
        if avg_ratio >= cfg.threshold_ratio:
            self.gpt_first_trigger_rounds[vendor] = self.detection_round
            return True
        return False

    def _record_detection_type_stats(
        self, reports: List[Dict[str, Any]], ts_min: Optional[str], ts_max: Optional[str]
    ) -> Tuple[Dict[str, Any], List[str]]:
        totals = Counter()
        anomalies = Counter()
        update_date_counts: Dict[str, Counter] = {}
        for rec in reports:
            client_id = int(rec.get("client_id"))
            device_ids = [int(dev_id) for dev_id in rec.get("device_ids") or []]
            vendor = self._resolve_client_device_type(client_id, device_ids)
            totals[vendor] += 1
            if self._is_client_anomalous(rec):
                anomalies[vendor] += 1
                date_counter = update_date_counts.setdefault(vendor, Counter())
                for dev_id in device_ids:
                    info = self.cfg.update_detection.vendor_map.get(int(dev_id))
                    if info and info.update_date:
                        normalized = _normalize_iso_date(info.update_date)
                        date_key = normalized if normalized else info.update_date
                        date_counter[date_key] += 1
            self._update_vendor_device_ids(device_ids)

        per_vendor: Dict[str, Any] = {}
        triggered_vendors: List[str] = []
        for vendor, total in totals.items():
            anomalous = anomalies.get(vendor, 0)
            ratio = anomalous / float(total) if total else 0.0
            record = {
                "round": self.detection_round,
                "active_clients": total,
                "clients_anomalous": anomalous,
                "anomaly_ratio": ratio,
                "ts_min": ts_min,
                "ts_max": ts_max,
                "update_dates": dict(update_date_counts.get(vendor, Counter())),
            }
            self.detection_type_history.setdefault(vendor, []).append(record)
            per_vendor[vendor] = {
                "active_clients": total,
                "clients_anomalous": anomalous,
                "anomaly_ratio": ratio,
                "update_dates": dict(update_date_counts.get(vendor, Counter())),
            }
            if self._check_gpt_trigger(vendor):
                triggered_vendors.append(vendor)

        return per_vendor, triggered_vendors

    def _build_gpt_tasks(self) -> List[Dict[str, Any]]:
        cfg = self.cfg.update_detection.gpt_lookup
        tasks: List[Dict[str, Any]] = []
        for vendor, trigger_round in sorted(self.gpt_first_trigger_rounds.items(), key=lambda item: item[1]):
            history = self.detection_type_history.get(vendor, [])
            if not history:
                continue
            idx = next((i for i, rec in enumerate(history) if rec["round"] == trigger_round), None)
            if idx is None or idx < cfg.window_rounds - 1:
                continue
            window_records = history[idx - cfg.window_rounds + 1 : idx + 1]
            window_avg_ratio = sum(r["anomaly_ratio"] for r in window_records) / float(cfg.window_rounds)
            trigger_rec = history[idx]
            update_date_counts: Counter = Counter()
            for date_str, count in (trigger_rec.get("update_dates") or {}).items():
                update_date_counts[date_str] += int(count)
            chosen_update_date = None
            if update_date_counts:
                chosen_update_date = sorted(
                    update_date_counts.items(), key=lambda item: (-item[1], item[0])
                )[0][0]
            tasks.append(
                {
                    "device_type": vendor,
                    "first_trigger_round": trigger_round,
                    "threshold_ratio": cfg.threshold_ratio,
                    "window_rounds": cfg.window_rounds,
                    "window_avg_ratio": window_avg_ratio,
                    "window_ratios": [
                        {
                            "round": rec["round"],
                            "ratio": rec["anomaly_ratio"],
                            "active_clients": rec["active_clients"],
                            "anomalous_clients": rec["clients_anomalous"],
                        }
                        for rec in window_records
                    ],
                    "trigger_ts_min": trigger_rec.get("ts_min"),
                    "trigger_ts_max": trigger_rec.get("ts_max"),
                    "window_days": cfg.window_days,
                    "trusted_sources": cfg.trusted_sources.get(vendor, []),
                    "device_ids": sorted(self.vendor_device_ids.get(vendor, set())),
                    "update_date": chosen_update_date,
                    "update_date_counts": dict(update_date_counts),
                }
            )
        return tasks

    def finalize_detection(self) -> None:
        if self.gpt_lookup_completed:
            return
        self.gpt_lookup_completed = True
        cfg = self.cfg.update_detection.gpt_lookup
        if not cfg.enabled:
            return
        tasks = self._build_gpt_tasks()
        for task in tasks:
            self.log_gpt_request(task)
        if tasks:
            run_gpt_lookup(tasks, cfg, self.log_gpt_result, self.logger)

    def apply_server_optimizer(self, averaged_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        opt_type = self.server_opt_type
        if opt_type == "fedavg":
            return averaged_state
        current = self.global_state
        if opt_type == "fedavgm":
            new_state = {}
            for key, avg_tensor in averaged_state.items():
                curr = current[key]
                if not torch.is_floating_point(curr):
                    new_state[key] = avg_tensor
                    continue
                delta = curr - avg_tensor
                buf = self.server_velocity.get(key)
                if buf is None:
                    buf = torch.zeros_like(curr)
                buf = self.server_momentum * buf + delta
                self.server_velocity[key] = buf
                new_state[key] = curr - self.server_lr * buf
            return new_state
        if opt_type == "fedadam":
            self.server_adam_t += 1
            new_state = {}
            for key, avg_tensor in averaged_state.items():
                curr = current[key]
                if not torch.is_floating_point(curr):
                    new_state[key] = avg_tensor
                    continue
                grad = curr - avg_tensor
                m = self.server_adam_m.get(key)
                v = self.server_adam_v.get(key)
                if m is None:
                    m = torch.zeros_like(curr)
                if v is None:
                    v = torch.zeros_like(curr)
                m = self.server_beta1 * m + (1.0 - self.server_beta1) * grad
                v = self.server_beta2 * v + (1.0 - self.server_beta2) * grad.pow(2)
                m_hat = m / (1.0 - self.server_beta1 ** self.server_adam_t)
                v_hat = v / (1.0 - self.server_beta2 ** self.server_adam_t)
                new_state[key] = curr - self.server_lr * m_hat / (torch.sqrt(v_hat) + self.server_eps)
                self.server_adam_m[key] = m
                self.server_adam_v[key] = v
            return new_state
        self.logger.warning("Unknown server optimizer '%s', falling back to fedavg.", opt_type)
        return averaged_state

    def _init_logger(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("server")
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_path, mode="a")
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.propagate = False
        return logger

    def _load_global_test(self, run_dir: Path):
        if self.cfg.data.loader == "ml_stream":
            if not self.cfg.data.global_test_dir or not self.cfg.data.global_test_pattern:
                return None
            files = discover_device_files(self.cfg.data.global_test_dir, self.cfg.data.global_test_pattern)
            if not files:
                return None
            return build_stream_dataloader(
                files,
                self.cfg.data.label_column,
                batch_size=self.cfg.fl.batch_size,
                shuffle=False,
                drop_columns=self.cfg.anomaly.columns_to_drop,
                val_ratio=0.0,
                mode="eval",
                seed=self.cfg.seed,
            )
        test_csv = run_dir / "data_splits" / "global_test.csv"
        test_parquet = run_dir / "data_splits" / "global_test.parquet"
        path: Optional[Path] = None
        if test_csv.exists():
            path = test_csv
        elif test_parquet.exists():
            path = test_parquet
        if path is None:
            return None
        return build_anomaly_dataloader(
            path,
            self.cfg.data.label_column,
            batch_size=self.cfg.fl.batch_size,
            shuffle=False,
            drop_columns=self.cfg.anomaly.columns_to_drop,
        )

    def _infer_input_dim(self, run_dir: Path, label_column: str) -> Optional[int]:
        if self.cfg.data.loader == "ml_stream":
            if self.cfg.data.global_test_dir and self.cfg.data.global_test_pattern:
                files = discover_device_files(self.cfg.data.global_test_dir, self.cfg.data.global_test_pattern)
                if files:
                    return infer_feature_dim_stream(files[0], label_column, self.cfg.anomaly.columns_to_drop)
        test_csv = run_dir / "data_splits" / "global_test.csv"
        test_parquet = run_dir / "data_splits" / "global_test.parquet"
        if test_csv.exists():
            return infer_feature_dim(test_csv, label_column, self.cfg.anomaly.columns_to_drop)
        if test_parquet.exists():
            return infer_feature_dim(test_parquet, label_column, self.cfg.anomaly.columns_to_drop)
        # fallback: first client train file
        ds_dir = run_dir / "data_splits"
        for client_dir in ds_dir.glob("client_*"):
            manifest = client_dir / "train_files.txt"
            if manifest.exists() and self.cfg.data.loader == "ml_stream":
                files = [Path(line.strip()) for line in manifest.read_text().splitlines() if line.strip()]
                if files:
                    return infer_feature_dim_stream(files[0], label_column, self.cfg.anomaly.columns_to_drop)
            for name in ("train.csv", "train.parquet"):
                candidate = client_dir / name
                if candidate.exists():
                    return infer_feature_dim(candidate, label_column, self.cfg.anomaly.columns_to_drop)
        return None

    def _load_val_loaders(self, run_dir: Path):
        loaders = {}
        for client_dir in (run_dir / "data_splits").glob("client_*"):
            if self.cfg.data.loader == "ml_stream":
                manifest = client_dir / "train_files.txt"
                if manifest.exists():
                    files = [Path(line.strip()) for line in manifest.read_text().splitlines() if line.strip()]
                    if files and self.cfg.anomaly.val_ratio > 0:
                        loaders[int(client_dir.name.split("_")[-1])] = build_stream_dataloader(
                            files,
                            self.cfg.data.label_column,
                            batch_size=self.cfg.fl.batch_size,
                            shuffle=False,
                            drop_columns=self.cfg.anomaly.columns_to_drop,
                            val_ratio=self.cfg.anomaly.val_ratio,
                            mode="val",
                            seed=self.cfg.seed,
                        )
                    continue
            val_csv = client_dir / "val.csv"
            val_parquet = client_dir / "val.parquet"
            val_path = val_csv if val_csv.exists() else val_parquet if val_parquet.exists() else None
            if not val_path:
                continue
            loaders[int(client_dir.name.split("_")[-1])] = build_anomaly_dataloader(
                val_path,
                self.cfg.data.label_column,
                batch_size=self.cfg.fl.batch_size,
                shuffle=False,
                drop_columns=self.cfg.anomaly.columns_to_drop,
            )
        return loaders

    def evaluate_and_log(self, round_idx: int):
        device = torch.device("cpu")
        self.global_model.load_state_dict(self.global_state)
        self.global_model.to(device)

        # Collect validation reconstruction errors (client val splits)
        all_errs = []
        all_labels = []
        for loader in self.val_loaders.values():
            errs, labels = reconstruction_errors(self.global_model, loader, device)
            if errs.numel():
                all_errs.append(errs)
                all_labels.append(labels)

        val_errs = torch.cat(all_errs, dim=0) if all_errs else torch.tensor([])
        val_labels = torch.cat(all_labels, dim=0) if all_labels else torch.tensor([])
        val_loss = val_errs.mean().item() if val_errs.numel() else None

        # Evaluate on global test set once (re-used for thresholds and metrics)
        test_errs = test_labels = None
        if self.global_test_loader:
            test_errs, test_labels = reconstruction_errors(self.global_model, self.global_test_loader, device)

        # Choose which set to derive thresholds from (val by default; can mirror ML by using test)
        threshold_errors = val_errs
        threshold_labels = val_labels
        eval_test_errs = test_errs
        eval_test_labels = test_labels
        if self.cfg.anomaly.threshold_from_global_test and test_errs is not None and test_labels is not None:
            threshold_errors = test_errs
            threshold_labels = test_labels
            split_ratio = self.cfg.anomaly.threshold_split_ratio
            if 0.0 < split_ratio < 1.0 and threshold_errors.numel():
                if self.cfg.anomaly.threshold_split_per_device and self.cfg.data.global_test_dir and self.cfg.data.global_test_pattern:
                    by_device = {}
                    for path in discover_device_files(self.cfg.data.global_test_dir, self.cfg.data.global_test_pattern):
                        dev_id = _extract_device_id(path)
                        if dev_id is None:
                            continue
                        if self.cfg.data.loader == "ml_stream":
                            dl = build_stream_dataloader(
                                [path],
                                self.cfg.data.label_column,
                                batch_size=self.cfg.fl.batch_size,
                                shuffle=False,
                                drop_columns=self.cfg.anomaly.columns_to_drop,
                                val_ratio=0.0,
                                mode="eval",
                                seed=self.cfg.seed,
                            )
                        else:
                            dl = build_anomaly_dataloader(
                                path,
                                self.cfg.data.label_column,
                                batch_size=self.cfg.fl.batch_size,
                                shuffle=False,
                                drop_columns=self.cfg.anomaly.columns_to_drop,
                            )
                        errs, labels = reconstruction_errors(self.global_model, dl, device)
                        if errs.numel():
                            by_device.setdefault(dev_id, []).append((errs, labels))
                    thresh_errs_list = []
                    thresh_labels_list = []
                    eval_errs_list = []
                    eval_labels_list = []
                    for dev_id, chunks in by_device.items():
                        dev_errs = torch.cat([e for e, _ in chunks], dim=0)
                        dev_labels = torch.cat([l for _, l in chunks], dim=0)
                        n_total = dev_errs.numel()
                        n_eval = int(n_total * split_ratio)
                        if 0 < n_eval < n_total:
                            rng = np.random.RandomState(self.cfg.seed + int(dev_id))
                            perm = rng.permutation(n_total)
                            eval_idx = perm[:n_eval]
                            thresh_idx = perm[n_eval:]
                            thresh_errs_list.append(dev_errs[thresh_idx])
                            thresh_labels_list.append(dev_labels[thresh_idx])
                            eval_errs_list.append(dev_errs[eval_idx])
                            eval_labels_list.append(dev_labels[eval_idx])
                        else:
                            thresh_errs_list.append(dev_errs)
                            thresh_labels_list.append(dev_labels)
                    if thresh_errs_list:
                        threshold_errors = torch.cat(thresh_errs_list, dim=0)
                        threshold_labels = torch.cat(thresh_labels_list, dim=0)
                    if eval_errs_list:
                        eval_test_errs = torch.cat(eval_errs_list, dim=0)
                        eval_test_labels = torch.cat(eval_labels_list, dim=0)
                else:
                    n_total = threshold_errors.numel()
                    n_eval = int(n_total * split_ratio)
                    if 0 < n_eval < n_total:
                        rng = np.random.RandomState(self.cfg.seed)
                        perm = rng.permutation(n_total)
                        eval_idx = perm[:n_eval]
                        thresh_idx = perm[n_eval:]
                        threshold_errors = threshold_errors[thresh_idx]
                        threshold_labels = threshold_labels[thresh_idx]
                        eval_test_errs = test_errs[eval_idx]
                        eval_test_labels = test_labels[eval_idx]

        thresholds_by_name: Dict[str, float] = {}
        val_metrics_by_threshold: Dict[str, Dict[str, float]] = {}

        if threshold_errors.numel():
            thresholds_by_name = compute_roc_thresholds(
                threshold_errors,
                threshold_labels,
                min_tpr=0.95,
                max_fpr=self.cfg.anomaly.target_fpr,
                cutoff=self.cfg.anomaly.label_binarize_cutoff,
                mode=self.cfg.anomaly.label_mode,
            )
            if not thresholds_by_name:
                # fallback: target FPR quantile if ROC not computable
                thresholds_by_name = {
                    "target_fpr": pick_threshold(
                        threshold_errors,
                        threshold_labels,
                        self.cfg.anomaly.target_fpr,
                        self.cfg.anomaly.label_binarize_cutoff,
                        mode=self.cfg.anomaly.label_mode,
                    )
                }
        else:
            self.logger.info("No data available to compute thresholds this round.")

        metrics_by_threshold: Dict[str, Dict[str, float]] = {}
        for name, thr in thresholds_by_name.items():
            if val_errs.numel():
                val_metrics_by_threshold[name] = anomaly_metrics(
                    val_errs,
                    val_labels,
                    thr,
                    self.cfg.anomaly.label_binarize_cutoff,
                    mode=self.cfg.anomaly.label_mode,
                )
            if eval_test_errs is not None and eval_test_labels is not None:
                metrics_by_threshold[name] = anomaly_metrics(
                    eval_test_errs,
                    eval_test_labels,
                    thr,
                    self.cfg.anomaly.label_binarize_cutoff,
                    mode=self.cfg.anomaly.label_mode,
                )

        # Choose default threshold variant for logging/compat
        default_thr_name = getattr(self.cfg.comparison, "threshold_variant", "balanced")
        if default_thr_name not in thresholds_by_name and thresholds_by_name:
            default_thr_name = next(iter(thresholds_by_name.keys()))
        chosen_threshold = thresholds_by_name.get(default_thr_name)
        chosen_metrics = metrics_by_threshold.get(default_thr_name, {}) if metrics_by_threshold else {}
        chosen_val_metrics = val_metrics_by_threshold.get(default_thr_name, {}) if val_metrics_by_threshold else {}
        # Persist chosen threshold for downstream logging/ES/client metrics
        if chosen_threshold is not None:
            self.threshold = chosen_threshold
        auroc = chosen_metrics.get("auroc")
        aupr = chosen_metrics.get("aupr")
        tpr = chosen_metrics.get("tpr")
        fpr = chosen_metrics.get("fpr")

        record = {
            "round": round_idx,
            "threshold_variant": default_thr_name,
            "threshold": chosen_threshold,
            "thresholds": thresholds_by_name,
            "metrics_by_threshold": metrics_by_threshold,
            "val_metrics_by_threshold": val_metrics_by_threshold,
            "auroc": chosen_metrics.get("auroc"),
            "aupr": chosen_metrics.get("aupr"),
            "tpr": chosen_metrics.get("tpr"),
            "fpr": chosen_metrics.get("fpr"),
            "precision": chosen_metrics.get("precision"),
            "recall": chosen_metrics.get("recall"),
            "f1": chosen_metrics.get("f1"),
            "accuracy": chosen_metrics.get("accuracy"),
            "tp": chosen_metrics.get("tp"),
            "fp": chosen_metrics.get("fp"),
            "tn": chosen_metrics.get("tn"),
            "fn": chosen_metrics.get("fn"),
            "val_auroc": chosen_val_metrics.get("auroc"),
            "val_aupr": chosen_val_metrics.get("aupr"),
            "val_loss": val_loss,
        }
        # Decide monitor value for early stopping
        if self.cfg.early_stopping.monitor == "val_loss":
            monitor_value = val_loss
        else:
            monitor_value = chosen_val_metrics.get(self.cfg.early_stopping.monitor) if chosen_val_metrics else None

        es_payload = self._maybe_update_early_stopping(round_idx, monitor_value)
        record["early_stopping"] = es_payload
        with self.metrics_log.open("a") as f:
            f.write(json.dumps(record) + "\n")
        self.logger.info(
            "Round %s metrics auroc=%.4f aupr=%.4f tpr=%.4f fpr=%.4f thr=%.6f",
            round_idx,
            auroc or 0.0,
            aupr or 0.0,
            tpr or 0.0,
            fpr or 0.0,
            self.threshold or 0.0,
        )
        self._write_client_metrics(device)

    def _write_client_metrics(self, device: torch.device):
        """Write per-client score CSVs using their val splits."""
        if self.threshold is None or not self.val_loaders:
            return
        for cid, loader in self.val_loaders.items():
            errs, labels = reconstruction_errors(self.global_model, loader, device)
            if errs.numel() == 0:
                continue
            alerts = (errs > self.threshold).int()
            out_path = self.run_dir / "metrics" / f"client_{cid}_metrics.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            import pandas as pd  # local import to avoid unused when not needed

            df = pd.DataFrame(
                {
                    "score": errs.numpy(),
                    "alert": alerts.numpy(),
                    "label": labels.numpy(),
                }
            )
            df.to_csv(out_path, index=False)

    def _maybe_update_early_stopping(self, round_idx: int, monitor_value: Optional[float]) -> Dict[str, Optional[float]]:
        """Update early stopping trackers based on a monitor value and trigger stop if needed."""
        es = self.cfg.early_stopping
        allow_tracking = es.enabled or es.track_best_if_disabled
        payload = {
            "enabled": es.enabled,
            "active": self.early_stopping_active,
            "track_best_if_disabled": es.track_best_if_disabled,
            "tracking_only": False,
            "monitor": es.monitor,
            "mode": es.mode,
            "min_delta": es.min_delta,
            "patience": es.patience,
            "min_rounds": es.min_rounds,
            "value": None,
            "best": self.best_metric,
            "best_round": self.best_round,
            "no_improve_rounds": self.no_improve_rounds,
            "stopped": False,
            "restored_best": False,
            "reason": None,
        }
        if not allow_tracking:
            payload["reason"] = "disabled_in_config"
            return payload
        payload["value"] = monitor_value
        if monitor_value is None:
            payload["reason"] = "missing_monitor_metric"
            return payload
        if not self.early_stopping_active and not es.track_best_if_disabled and es.enabled:
            payload["reason"] = "insufficient_rounds"
            return payload
        if not es.enabled or not self.early_stopping_active:
            payload["tracking_only"] = True

        improved = False
        if self.best_metric is None:
            improved = True
        else:
            if es.mode == "max":
                improved = monitor_value > self.best_metric + es.min_delta
            elif es.mode == "min":
                improved = monitor_value < self.best_metric - es.min_delta
        if improved:
            self.best_metric = monitor_value
            self.best_round = round_idx
            self.best_state = {k: v.clone() for k, v in self.global_state.items()}
            self.best_threshold = self.threshold
            self.no_improve_rounds = 0
            payload["best"] = self.best_metric
            payload["best_round"] = self.best_round
            payload["no_improve_rounds"] = self.no_improve_rounds
            payload["reason"] = "improved"
            # Save best checkpoint immediately to avoid losing it on crash.
            best_path = self.artifacts_dir / "global_best.pt"
            self.global_model.load_state_dict(self.global_state)
            torch.save(self.global_model, best_path)
            self.logger.info(
                "Early stopping: new best %s=%.4f at round %s; saved %s",
                es.monitor,
                monitor_value,
                round_idx,
                best_path,
            )
            return payload

        self.no_improve_rounds += 1
        payload["no_improve_rounds"] = self.no_improve_rounds
        payload["reason"] = "no_improvement"
        if es.enabled and self.early_stopping_active and self.no_improve_rounds >= es.patience and round_idx >= es.min_rounds:
            self.stop_requested = True
            payload["stopped"] = True
            if es.restore_best and self.best_state is not None:
                self.global_state = {k: v.clone() for k, v in self.best_state.items()}
                self.best_threshold = self.best_threshold if self.best_threshold is not None else self.threshold
                if self.best_threshold is not None:
                    self.threshold = self.best_threshold
                self.global_model.load_state_dict(self.global_state)
                payload["restored_best"] = True
            self.logger.info(
                "Early stopping triggered at round %s (patience=%s). Best %s=%.4f at round %s.",
                round_idx,
                es.patience,
                es.monitor,
                self.best_metric or float("nan"),
                self.best_round,
            )
            stop_path = self.artifacts_dir / "global_best.pt"
            if stop_path.exists():
                self.logger.info("Best checkpoint already saved at %s", stop_path)
            else:
                torch.save(self.global_model, stop_path)
                self.logger.info("Saved best checkpoint at %s", stop_path)
            if self.cfg.update_detection.enabled:
                self.logger.info("Early stopping triggered; update detection enabled, deferring shutdown.")
            elif not self.shutdown_scheduled:
                self.shutdown_scheduled = True
                threading.Thread(target=_shutdown_server, kwargs={"grace": 30}, daemon=True).start()
            return payload

        return payload

    def save_global(self, round_idx: int):
        path = self.artifacts_dir / f"global_round_{round_idx}.pt"
        self.global_model.load_state_dict(self.global_state)
        torch.save(self.global_model, path)
        self.logger.info("Saved global checkpoint at %s", path)


state: Optional[ServerState] = None


@app.route("/status", methods=["GET"])
def status():
    return jsonify(
        {
            "phase": state.phase,
            "round": state.current_round,
            "detect_round": state.detection_round if state.phase == "detect" else None,
            "updates_received": len(state.updates),
            "total_clients": state.cfg.clients.num_clients,
            "total_rounds": state.cfg.fl.rounds,
            "active_clients": len(state.active_clients) if state.phase == "detect" else state.cfg.clients.num_clients,
        }
    )


@app.route("/global", methods=["GET"])
def get_global():
    if state.phase == "train":
        stop_flag = state.stop_requested and not state.cfg.update_detection.enabled
        if state.current_round >= state.cfg.fl.rounds and not state.cfg.update_detection.enabled:
            stop_flag = True
        round_idx = state.current_round
        total_rounds = state.cfg.fl.rounds
    else:
        stop_flag = (
            state.detection_stop_requested
            or state.detection_round >= state.cfg.update_detection.rounds
            or len(state.active_clients) == 0
        )
        round_idx = state.detection_round
        total_rounds = state.cfg.update_detection.rounds
    payload = {
        "phase": state.phase,
        "round": round_idx,
        "train_round": state.current_round,
        "detect_round": state.detection_round,
        "total_rounds": total_rounds,
        "train_total_rounds": state.cfg.fl.rounds,
        "detect_total_rounds": state.cfg.update_detection.rounds if state.cfg.update_detection.enabled else 0,
        "state": encode_state_dict(state.global_state),
        "stop": stop_flag,
        "threshold": state.detection_threshold if state.phase == "detect" else state.threshold,
        "active_clients": len(state.active_clients) if state.phase == "detect" else state.cfg.clients.num_clients,
    }
    return jsonify(payload)


@app.route("/update", methods=["POST"])
def receive_update():
    data = request.get_json(force=True)
    client_id = data.get("client_id")
    round_idx = data.get("round")
    encoded_state = data.get("state")
    num_samples = data.get("num_samples", 0)
    if client_id is None or round_idx is None or encoded_state is None:
        return jsonify({"error": "client_id, round, state, and num_samples are required"}), 400
    with state.lock:
        if round_idx != state.current_round:
            return jsonify({"error": f"Stale update for round {round_idx}, current round {state.current_round}"}), 409
        try:
            num_samples = int(num_samples)
        except Exception:
            num_samples = 0
        state.updates[client_id] = {"state": decode_state_dict(encoded_state), "num_samples": max(num_samples, 0)}
        if len(state.updates) >= state.cfg.clients.num_clients:
            round_idx = state.current_round + 1
            updates = list(state.updates.values())
            states = [u["state"] for u in updates]
            weights = [u["num_samples"] for u in updates]
            total_samples = sum(weights)
            if total_samples <= 0:
                weights = [1.0 for _ in updates]
                total_samples = sum(weights)
            with state.runtime.span(
                "aggregation",
                phase="aggregation",
                round_idx=round_idx,
                extra={"num_clients": len(updates), "total_samples": total_samples},
            ):
                aggregated = fedavg_weighted(states, weights)
                state.global_state = state.apply_server_optimizer(aggregated)
                state.global_model.load_state_dict(state.global_state)
            if (state.current_round + 1) % state.cfg.artifacts.save_global_every == 0:
                with state.runtime.span("save_global", phase="artifacts", round_idx=round_idx):
                    state.save_global(round_idx)
            with state.runtime.span("server_eval", phase="server_eval", round_idx=round_idx):
                state.evaluate_and_log(round_idx)
            state.updates.clear()
            state.current_round += 1
            training_done = state.current_round >= state.cfg.fl.rounds or state.stop_requested
            if training_done and state.cfg.update_detection.enabled:
                state.start_detection_phase()
            elif state.current_round >= state.cfg.fl.rounds and not state.shutdown_scheduled:
                state.logger.info("All rounds completed (%s). Will shutdown after grace period for clients to exit.", state.current_round)
                state.shutdown_scheduled = True
                threading.Thread(target=_shutdown_server, kwargs={"grace": 30}, daemon=True).start()
    return jsonify({"status": "ok", "round": state.current_round})


@app.route("/detect", methods=["POST"])
def receive_detection():
    data = request.get_json(force=True)
    client_id = data.get("client_id")
    round_idx = data.get("round")
    if client_id is None or round_idx is None:
        return jsonify({"error": "client_id and round are required"}), 400
    with state.lock:
        if state.phase != "detect":
            return jsonify({"error": "detection not active"}), 409
        if client_id not in state.active_clients:
            return jsonify({"status": "ignored", "reason": "inactive", "round": state.detection_round}), 200

        done = bool(data.get("done", False))
        num_samples = int(data.get("num_samples", 0) or 0)
        num_anomalies = int(data.get("num_anomalies", 0) or 0)
        anomaly_rate = data.get("anomaly_rate")
        if anomaly_rate is None and num_samples > 0:
            anomaly_rate = num_anomalies / float(num_samples)
        ts_min = data.get("ts_min")
        ts_max = data.get("ts_max")
        device_ids = data.get("device_ids") or []

        client_record = {
            "round": int(round_idx),
            "client_id": int(client_id),
            "num_samples": num_samples,
            "num_anomalies": num_anomalies,
            "anomaly_rate": anomaly_rate,
            "ts_min": ts_min,
            "ts_max": ts_max,
            "device_ids": device_ids,
            "done": done,
        }
        state.log_detection_client(client_record)

        if done:
            state.active_clients.discard(int(client_id))
            state.detection_reports.pop(int(client_id), None)
        else:
            if round_idx != state.detection_round:
                return jsonify({"error": f"Stale detect round {round_idx}, current {state.detection_round}"}), 409
            state.detection_reports[int(client_id)] = client_record

        if state.active_clients and len(state.detection_reports) >= len(state.active_clients):
            reports = [state.detection_reports[cid] for cid in state.active_clients if cid in state.detection_reports]
            if len(reports) == len(state.active_clients):
                active_clients = len(state.active_clients)
                clients_anomalous = sum(1 for r in reports if state._is_client_anomalous(r))
                anomaly_total = sum(int(r.get("num_anomalies") or 0) for r in reports)
                anomaly_ratio = clients_anomalous / float(active_clients) if active_clients else 0.0
                ts_min_vals = [r.get("ts_min") for r in reports if r.get("ts_min")]
                ts_max_vals = [r.get("ts_max") for r in reports if r.get("ts_max")]
                ts_min_agg = min(ts_min_vals) if ts_min_vals else None
                ts_max_agg = max(ts_max_vals) if ts_max_vals else None

                per_vendor_stats, gpt_triggered_vendors = state._record_detection_type_stats(
                    reports, ts_min_agg, ts_max_agg
                )
                gpt_triggered = bool(gpt_triggered_vendors)

                server_record = {
                    "round": state.detection_round,
                    "active_clients": active_clients,
                    "clients_reported": len(reports),
                    "clients_anomalous": clients_anomalous,
                    "anomaly_ratio": anomaly_ratio,
                    "anomaly_total": anomaly_total,
                    "ts_min": ts_min_agg,
                    "ts_max": ts_max_agg,
                    "gpt_triggered": gpt_triggered,
                    "gpt_triggered_vendors": gpt_triggered_vendors,
                    "per_vendor": per_vendor_stats,
                }
                state.log_detection_server(server_record)

                state.detection_reports.clear()
                state.detection_round += 1

        if not state.active_clients:
            state.detection_stop_requested = True
        if state.detection_round >= state.cfg.update_detection.rounds:
            state.detection_stop_requested = True
        if state.detection_stop_requested and not state.detection_shutdown_scheduled:
            state.detection_shutdown_scheduled = True
            state.finalize_detection()
            threading.Thread(target=_shutdown_server, kwargs={"grace": 30}, daemon=True).start()

    return jsonify(
        {
            "status": "ok",
            "round": state.detection_round,
            "active_clients": len(state.active_clients),
        }
    )


def parse_args():
    parser = argparse.ArgumentParser(description="FL Server")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--run-dir", required=True, help="Prepared run directory with data_splits")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def _shutdown_server(grace: int = 30):
    """Stop the Flask development server after a grace period."""
    time.sleep(grace)
    try:
        func = request.environ.get("werkzeug.server.shutdown")
        if func:
            func()
        else:
            # Fallback hard exit if shutdown not available
            import os
            os._exit(0)
    except Exception:
        import os
        os._exit(0)


def main():
    global state
    args = parse_args()
    try:
        cfg = load_config(Path(args.config))
    except ConfigError as exc:
        raise SystemExit(f"[config error] {exc}")
    try:
        state = ServerState(cfg, Path(args.run_dir))
    except ValueError as exc:
        raise SystemExit(f"[model load error] {exc}")
    state.logger.info("Starting server on %s:%s", args.host, args.port)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
