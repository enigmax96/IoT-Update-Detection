# IoT Update Detection – Federated Learning Toolkit

Config-driven experiments for detecting anomalous IoT firmware/traffic updates, and optional post-training update-detection. One command prepares data splits, spins up a Flask server plus N clients via Docker Compose, trains, evaluates, and compares against baseline ML results.

## Note

For standard training + baseline comparison, you must provide external ML artifacts (the trained baseline model and its evaluation JSON). Without those artifacts, only the update-detection portion can be executed.

![ML/FL dependency diagram](ml_fl_dependency.png)

## Quickstart

Requirements: Python 3.10+, pip, Docker with Compose v2, and data paths that match your config.
Check the [example_config.yaml file](example_config.yaml) for an explanation of all config knobs.

```bash
pip install --no-cache-dir -r requirements.txt
python3 main.py --config example_config.yaml
```

What happens:

1. `pipeline.main` validates the YAML, sets seeds, and creates `run_<timestamp>_<name>` under `experiment.output_root`.
2. `pipeline.data_manager` builds `data_splits/` for each client (CSV or Parquet) and an optional `global_test.*`.
3. A per-run `compose/docker-compose.yaml` is written and brought up (`docker compose ... up --build`), running one server + N clients.
4. Metrics and artifacts land in `run_*/metrics` and `run_*/artifacts` (global checkpoints every round; best checkpoint when early stopping triggers).
5. If `comparison.enabled`, baseline JSON files (`base_*.json`) are loaded and `metrics/comparison.csv` is produced.

Run output layout (inside the generated run dir):

- `config.yaml`, `seeds.yaml`
- `data_splits/` (client train/val + `global_test.*`)
- `logs/server.log`, `logs/client_<id>.log`
- `metrics/server.jsonl`, `metrics/client_<id>_metrics.csv`, optional `metrics/plots/*.png`
- `artifacts/global_round_<k>.pt`, `artifacts/global_best.pt`
- `compose/docker-compose.yaml`

## Operating modes

- **Standard training (default):** Train N clients, aggregate each round, pick thresholds from client val splits or `global_test`, and log metrics to `server.jsonl`.
- **Detection phase (`update_detection.enabled=true`):** After training, stream normal + update traffic, inject update batches with jitter, emit per-round anomaly stats, and (optionally) trigger GPT changelog lookups when rolling anomaly ratios breach `threshold_ratio`.
- **Detection-only:** Skip training; supply `update_detection.detection_only.model_path` (checkpoint) and either `metrics_path` or `threshold_override`.

## Repository map

- `pipeline/main.py` – driver: load config, prep run dir, spawn compose, compare baselines, render runtime plots.
- `pipeline/data_manager.py` – data discovery, per-client splits, synthetic fallback, optional val augmentation.
- `pipeline/server_app.py` – Flask server, FedAvg (with FedAvgM/FedAdam variants), thresholding, early stopping, detection phase.
- `pipeline/client_app.py` – client loop: pull global, train, push updates; optional detection streaming.
- `pipeline/runtime_utils.py` – dataloaders (CSV/Parquet/Arrow), FedAvg math, reconstruction errors, threshold selection, metrics.
- `pipeline/comparison.py` – align FL metrics with baseline ML JSONs and export comparison CSV/plots.
- `pipeline/gpt_lookup.py` – trusted-domain constrained changelog lookup via OpenAI Responses API.
- `docker/Dockerfile` – minimal Python 3.10 image; code bind-mounted at runtime.
- `sanity_checks/` – small scripts for ML/FL parity checks and threshold inspection.
