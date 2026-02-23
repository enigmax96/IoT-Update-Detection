"""FL client runtime using Flask server coordination."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests
import torch
import numpy as np
from torch import nn, optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import logging

from pipeline.config import ConfigError, load_config
from pipeline.detection_utils import build_detection_file_sets, build_detection_loaders, synthesize_round_window
from pipeline.runtime_utils import (
    decode_state_dict,
    encode_state_dict,
    build_anomaly_dataloader,
    build_stream_dataloader,
    build_autoencoder,
    infer_feature_dim,
    infer_feature_dim_stream,
)
from pipeline.runtime_metrics import RuntimeLogger

def _filter_optimizer_params(name: str, params: dict) -> dict:
    """Drop optimizer params that are invalid for the selected optimizer."""
    if not params:
        return {}
    allowed = {
        "sgd": {"lr", "momentum", "dampening", "weight_decay", "nesterov", "maximize", "foreach", "capturable"},
        "adam": {"lr", "betas", "eps", "weight_decay", "amsgrad", "foreach", "maximize", "capturable", "differentiable", "fused"},
    }.get(name, set())
    return {k: v for k, v in params.items() if k in allowed}


def _load_model_from_path(path: Path) -> nn.Module:
    from pipeline.models import TabularAutoencoder

    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([TabularAutoencoder]):
            obj = torch.load(path, map_location="cpu", weights_only=False)
    else:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, dict):
        raise ValueError(f"Checkpoint at {path} is a state_dict; provide a full model checkpoint for detection-only.")
    raise ValueError(f"Unsupported model format at {path}")


def _build_scheduler(optimizer: optim.Optimizer, cfg, local_epochs: int):
    sched_cfg = (cfg.fl.scheduler or {}) if hasattr(cfg.fl, "scheduler") else {}
    if not sched_cfg or not sched_cfg.get("enabled", False):
        return None
    sched_type = str(sched_cfg.get("type", "")).lower()
    params = dict(sched_cfg.get("params", {}) or {})
    if sched_type == "cosine":
        params.setdefault("T_max", max(1, int(local_epochs)))
        params.setdefault("eta_min", 0.0)
        return lr_scheduler.CosineAnnealingLR(optimizer, **params)
    if sched_type == "step":
        params.setdefault("step_size", max(1, int(local_epochs // 2) or 1))
        params.setdefault("gamma", 0.1)
        return lr_scheduler.StepLR(optimizer, **params)
    raise ValueError(f"Unknown scheduler type '{sched_type}' (expected 'cosine' or 'step').")


def train_one_round(
    model: nn.Module, dataloader: DataLoader, cfg, device: torch.device, optimizer: optim.Optimizer
) -> nn.Module:
    model.to(device)
    model.train()
    prox_mu = float(getattr(cfg.fl, "proximal_mu", 0.0) or 0.0)
    prox_params = None
    if prox_mu > 0:
        # Snapshot global parameters for FedProx regularization.
        prox_params = [p.detach().clone() for p in model.parameters()]
    scheduler = _build_scheduler(optimizer, cfg, cfg.fl.local_epochs)
    if scheduler is not None:
        sched_cfg = (cfg.fl.scheduler or {}) if hasattr(cfg.fl, "scheduler") else {}
        step_every_batch = bool(sched_cfg.get("step_every_batch", False))
    else:
        step_every_batch = False
    grad_clip_norm = getattr(cfg.fl, "grad_clip_norm", None)
    for _ in range(cfg.fl.local_epochs):
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = model.compute_loss((xb, xb, yb))
            if prox_mu > 0 and prox_params is not None:
                prox = torch.zeros((), device=device)
                for p, p0 in zip(model.parameters(), prox_params):
                    prox = prox + (p - p0).pow(2).sum()
                loss = loss + 0.5 * prox_mu * prox
            loss.backward()
            if grad_clip_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
            optimizer.step()
            if scheduler is not None and step_every_batch:
                scheduler.step()
        if scheduler is not None and not step_every_batch:
            scheduler.step()
    return model


def fetch_global(server_url: str):
    resp = requests.get(f"{server_url}/global")
    resp.raise_for_status()
    return resp.json()


def send_update(server_url: str, client_id: int, round_idx: int, state_dict, num_samples: int):
    payload = {
        "client_id": client_id,
        "round": round_idx,
        "state": encode_state_dict(state_dict),
        "num_samples": num_samples,
    }
    resp = requests.post(f"{server_url}/update", json=payload)
    resp.raise_for_status()
    return resp.json()


def send_detection_report(server_url: str, payload: dict):
    resp = requests.post(f"{server_url}/detect", json=payload)
    resp.raise_for_status()
    return resp.json()


def wait_for_phase_round(server_url: str, phase: str, target_round: int, poll_interval: float = 1.0):
    while True:
        info = fetch_global(server_url)
        if info.get("phase") == phase and info.get("round") >= target_round:
            return info
        time.sleep(poll_interval)


def wait_for_round(server_url: str, target_round: int, poll_interval: float = 1.0):
    return wait_for_phase_round(server_url, "train", target_round, poll_interval=poll_interval)


def wait_for_server(server_url: str, timeout: float = 60.0, interval: float = 1.0, logger: logging.Logger = None):
    """Wait until the server responds on /status or /global."""
    start = time.time()
    while True:
        try:
            resp = requests.get(f"{server_url}/status", timeout=3)
            if resp.ok:
                return
        except Exception:
            pass
        try:
            resp = requests.get(f"{server_url}/global", timeout=3)
            if resp.ok:
                return
        except Exception:
            pass
        if time.time() - start > timeout:
            msg = f"Server not reachable at {server_url} after {timeout} seconds"
            if logger:
                logger.error(msg)
            raise SystemExit(msg)
        time.sleep(interval)


def run_detection(
    model: nn.Module,
    cfg,
    device: torch.device,
    client_id: int,
    server_url: str,
    run_dir: Path,
    logger: logging.Logger,
    runtime: RuntimeLogger,
):
    det_cfg = cfg.update_detection
    if not det_cfg.enabled:
        return

    normal_files, update_files, device_ids = build_detection_file_sets(cfg, run_dir, client_id)
    if not normal_files:
        logger.error("No detection normal files available for client %s", client_id)
        send_detection_report(
            server_url,
            {"client_id": client_id, "round": 0, "done": True, "device_ids": device_ids},
        )
        return

    normal_loader, update_loader = build_detection_loaders(cfg, normal_files, update_files)
    normal_iter = iter(normal_loader)
    update_iter = iter(update_loader) if update_loader is not None else None
    rng = np.random.default_rng(cfg.seed + client_id + 1000)
    jitter_rng = np.random.default_rng(cfg.seed + client_id + 2000)
    jitter_rounds = int(det_cfg.injection.per_client_jitter_rounds or 0)
    jitter = int(jitter_rng.integers(-jitter_rounds, jitter_rounds + 1)) if jitter_rounds > 0 else 0
    update_start = max(0, int(det_cfg.injection.update_round) + jitter)
    update_end = update_start + int(det_cfg.injection.duration_rounds)

    current_round = 0
    logger.info("Client %s entering detection mode.", client_id)
    while True:
        global_info = wait_for_phase_round(server_url, "detect", current_round)
        if global_info.get("stop"):
            logger.info("Detection stop received at round %s", current_round)
            break
        threshold = global_info.get("threshold")
        if threshold is None:
            logger.error("No detection threshold from server; stopping detection.")
            send_detection_report(
                server_url,
                {"client_id": client_id, "round": current_round, "done": True, "device_ids": device_ids},
            )
            break

        model.load_state_dict(decode_state_dict(global_info["state"]))
        model.to(device)
        model.eval()

        in_update_window = det_cfg.injection.duration_rounds > 0 and update_start <= current_round < update_end

        num_samples = 0
        num_anomalies = 0
        with runtime.span("client_detect", phase="client_detect", round_idx=current_round):
            for _ in range(det_cfg.batches_per_round):
                use_update = bool(in_update_window and update_iter is not None and rng.random() < det_cfg.injection.update_ratio)
                batch = None
                if use_update:
                    try:
                        batch = next(update_iter)
                    except StopIteration:
                        if det_cfg.loop_if_exhausted and update_loader is not None:
                            update_iter = iter(update_loader)
                            try:
                                batch = next(update_iter)
                            except StopIteration:
                                update_iter = None
                                use_update = False
                        else:
                            update_iter = None
                            use_update = False
                if not use_update:
                    try:
                        batch = next(normal_iter)
                    except StopIteration:
                        if det_cfg.loop_if_exhausted:
                            normal_iter = iter(normal_loader)
                            try:
                                batch = next(normal_iter)
                            except StopIteration:
                                logger.info("Detection data exhausted for client %s at round %s", client_id, current_round)
                                send_detection_report(
                                    server_url,
                                    {"client_id": client_id, "round": current_round, "done": True, "device_ids": device_ids},
                                )
                                return
                        else:
                            logger.info("Detection data exhausted for client %s at round %s", client_id, current_round)
                            send_detection_report(
                                server_url,
                                {"client_id": client_id, "round": current_round, "done": True, "device_ids": device_ids},
                            )
                            return

                xb = batch[0] if isinstance(batch, (list, tuple)) else batch
                xb = xb.to(device)
                scores = model.compute_anomaly_score(xb)
                num_samples += int(scores.numel())
                if threshold is not None:
                    num_anomalies += int((scores > float(threshold)).sum().item())

        ts_min, ts_max = synthesize_round_window(
            det_cfg.time_mapping.base_date, current_round, det_cfg.time_mapping.round_duration_sec
        )
        payload = {
            "client_id": client_id,
            "round": current_round,
            "num_samples": num_samples,
            "num_anomalies": num_anomalies,
            "anomaly_rate": (num_anomalies / float(num_samples)) if num_samples > 0 else None,
            "ts_min": ts_min,
            "ts_max": ts_max,
            "device_ids": device_ids,
            "done": False,
        }
        send_detection_report(server_url, payload)
        current_round += 1
        if current_round >= det_cfg.rounds:
            logger.info("Detection rounds complete for client %s (%s rounds).", client_id, current_round)
            break


def parse_args():
    parser = argparse.ArgumentParser(description="FL Client")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--run-dir", required=True, help="Prepared run directory with data_splits")
    parser.add_argument("--client-id", type=int, required=True, help="Client ID (0-indexed)")
    parser.add_argument("--server-url", default="http://server:8080", help="FL server base URL")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        cfg = load_config(Path(args.config))
    except ConfigError as exc:
        raise SystemExit(f"[config error] {exc}")

    runtime = RuntimeLogger(
        Path(args.run_dir),
        role="client",
        client_id=args.client_id,
        enabled=cfg.runtime_analysis,
    )
    run_span = runtime.span("client_run", phase="end_to_end")

    log_path = Path(args.run_dir) / "logs" / f"client_{args.client_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"client_{args.client_id}")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, mode="a")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False

    try:
        inferred_dim = cfg.model.input_dim
        dataloader = None
        num_samples = 0
        if not cfg.update_detection.detection_only.enabled:
            client_dir = Path(args.run_dir) / "data_splits" / f"client_{args.client_id}"
            manifest_path = client_dir / "train_files.txt"
            train_files = None
            with runtime.span("data_load", phase="data_load"):
                if cfg.data.loader == "ml_stream" and manifest_path.exists():
                    train_files = [Path(line.strip()) for line in manifest_path.read_text().splitlines() if line.strip()]
                    if not train_files:
                        raise SystemExit(f"No train files listed for client {args.client_id}")
                    inferred_dim = infer_feature_dim_stream(train_files[0], cfg.data.label_column, cfg.anomaly.columns_to_drop)
                    if inferred_dim != cfg.model.input_dim:
                        logger.info(
                            "Inferred input_dim=%s from %s differs from config input_dim=%s, using inferred value.",
                            inferred_dim,
                            train_files[0],
                            cfg.model.input_dim,
                        )
                    dataloader = build_stream_dataloader(
                        train_files,
                        cfg.data.label_column,
                        cfg.fl.batch_size,
                        shuffle=True,
                        drop_columns=cfg.anomaly.columns_to_drop,
                        val_ratio=cfg.anomaly.val_ratio if cfg.anomaly.enabled else 0.0,
                        mode="train",
                        seed=cfg.seed,
                    )
                else:
                    train_path_csv = client_dir / "train.csv"
                    train_path_parquet = client_dir / "train.parquet"
                    train_path = train_path_csv if train_path_csv.exists() else train_path_parquet
                    if not train_path or not train_path.exists():
                        raise SystemExit(f"No train split found for client {args.client_id}")

                    inferred_dim = infer_feature_dim(train_path, cfg.data.label_column, cfg.anomaly.columns_to_drop)
                    if inferred_dim != cfg.model.input_dim:
                        logger.info(
                            "Inferred input_dim=%s from %s differs from config input_dim=%s, using inferred value.",
                            inferred_dim,
                            train_path,
                            cfg.model.input_dim,
                        )

                    dataloader = build_anomaly_dataloader(
                        train_path,
                        cfg.data.label_column,
                        cfg.fl.batch_size,
                        shuffle=True,
                        drop_columns=cfg.anomaly.columns_to_drop,
                    )
            try:
                num_samples = len(dataloader.dataset)
            except TypeError:
                num_samples = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        optimizer = None
        if cfg.update_detection.detection_only.enabled:
            model_path = Path(cfg.update_detection.detection_only.model_path)
            model = _load_model_from_path(model_path)
            model.to(device)
            logger.info("Loaded detection-only model from %s", model_path)
        else:
            model = build_autoencoder(
                inferred_dim,
                hidden_dims=cfg.model.ae_hidden_dims,
                latent_dim=cfg.model.ae_latent_dim,
                dropout=cfg.model.ae_dropout,
            )
            model.to(device)
            opt_params = _filter_optimizer_params(cfg.fl.optimizer, cfg.fl.optimizer_params)
            if cfg.fl.optimizer == "adam":
                optimizer = optim.Adam(model.parameters(), lr=cfg.fl.lr, **opt_params)
            else:
                optimizer = optim.SGD(model.parameters(), lr=cfg.fl.lr, **opt_params)

        current_round = 0
        logger.info("Client %s starting; server=%s", args.client_id, args.server_url)
        with runtime.span("wait_for_server", phase="startup"):
            wait_for_server(args.server_url, logger=logger)
        if cfg.update_detection.detection_only.enabled:
            run_detection(
                model=model,
                cfg=cfg,
                device=device,
                client_id=args.client_id,
                server_url=args.server_url,
                run_dir=Path(args.run_dir),
                logger=logger,
                runtime=runtime,
            )
            return
        while True:
            try:
                global_info = fetch_global(args.server_url)
            except requests.RequestException as exc:
                logger.error("Server unreachable during round %s: %s", current_round, exc)
                break
            if global_info.get("phase") == "detect":
                logger.info("Detection phase announced at train round %s", current_round)
                break
            if global_info.get("stop") or current_round >= cfg.fl.rounds:
                logger.info("Stop received or rounds complete at round %s", current_round)
                break
            if global_info["round"] != current_round:
                # wait until server at expected round
                global_info = wait_for_phase_round(args.server_url, "train", current_round)
            if global_info.get("phase") == "detect":
                logger.info("Detection phase announced during wait at round %s", current_round)
                break
            if global_info.get("stop"):
                logger.info("Stop received during wait at round %s", current_round)
                break
            # load global model state
            model.load_state_dict(decode_state_dict(global_info["state"]))
            with runtime.span(
                "client_train",
                phase="client_train",
                round_idx=current_round,
                extra={"num_samples": num_samples},
            ):
                train_one_round(model, dataloader, cfg, device, optimizer)
            with runtime.span(
                "send_update",
                phase="send_update",
                round_idx=current_round,
                extra={"num_samples": num_samples},
            ):
                send_update(args.server_url, args.client_id, current_round, model.state_dict(), num_samples)
            logger.info("Submitted update for round %s", current_round)
            current_round += 1
        if cfg.update_detection.enabled:
            run_detection(
                model=model,
                cfg=cfg,
                device=device,
                client_id=args.client_id,
                server_url=args.server_url,
                run_dir=Path(args.run_dir),
                logger=logger,
                runtime=runtime,
            )
    except BaseException as exc:
        run_span.finish(success=False, error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        run_span.finish(success=True)


if __name__ == "__main__":
    main()
