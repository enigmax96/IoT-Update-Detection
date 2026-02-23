"""Entry point for the FL experiment tool.

Current scope: load/validate config, set seeds, prepare run directory, and
populate data_splits (client train + optional global test).
"""

from __future__ import annotations

import argparse
import sys
import subprocess
from pathlib import Path

from .config import ConfigError, load_config
from .data_manager import DataError, prepare_data_splits
from .run_prep import prepare_run_directory, set_global_seeds
from .compose_builder import build_compose, write_compose
from .comparison import compare_with_baseline
from .runtime_metrics import RuntimeLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Federated Learning Experiment Tool")
    parser.add_argument("--config", required=True, help="Path to experiment config YAML")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg_path = Path(args.config)
    try:
        cfg = load_config(cfg_path)
    except ConfigError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 1

    seeds = set_global_seeds(cfg.seed)
    run_dir = prepare_run_directory(cfg, seeds)
    runtime = RuntimeLogger(run_dir, role="driver", enabled=cfg.runtime_analysis)
    with runtime.span("run", phase="end_to_end"):
        try:
            if cfg.update_detection.detection_only.enabled:
                print("[data_prep] detection_only enabled; skipping training data preparation.")
            else:
                with runtime.span("data_prep", phase="data_prep"):
                    prepare_data_splits(cfg, run_dir)
        except DataError as exc:
            print(f"[data error] {exc}", file=sys.stderr)
            return 1

        # Write per-run docker-compose
        compose_dict = build_compose(cfg, run_dir)
        compose_path = run_dir / "compose" / "docker-compose.yaml"
        write_compose(compose_dict, compose_path)

        print(f"Prepared run directory at: {run_dir}")
        print(f"Data splits written under: {run_dir / 'data_splits'}")
        print(f"Docker compose written to: {compose_path}")

        compose_cmd = ["docker", "compose", "-f", str(compose_path), "up", "--build"]
        print(f"Running docker compose (waits for all containers to exit): {' '.join(compose_cmd)}")
        try:
            with runtime.span("compose_up", phase="orchestration"):
                subprocess.run(compose_cmd, check=True)
        finally:
            down_cmd = ["docker", "compose", "-f", str(compose_path), "down"]
            print(f"Bringing down docker compose: {' '.join(down_cmd)}")
            with runtime.span("compose_down", phase="orchestration"):
                subprocess.run(down_cmd, check=False)
        if cfg.update_detection.enabled:
            print("[compare] update_detection enabled; skipping ML baseline comparison.")
        else:
            with runtime.span("compare_baseline", phase="comparison"):
                compare_with_baseline(cfg, run_dir)
        if cfg.runtime_analysis:
            try:
                from .plot_runtime import generate_runtime_plots

                generate_runtime_plots(run_dir)
            except Exception as exc:
                print(f"[runtime] plot generation failed: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
