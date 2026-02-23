"""Generate a per-run docker-compose file for server + clients."""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Dict, Any

from pipeline.config import ExperimentConfig


def build_compose(cfg: ExperimentConfig, run_dir: Path) -> Dict[str, Any]:
    """Return a docker-compose dict for server + N clients."""
    services = {}
    base_cmd = ["python3", "-m"]

    # Common volume mounts: repo code and run_dir
    code_mount = f"{Path.cwd()}:/app"
    run_mount = f"{run_dir}:/run"
    data_root = Path("/data/kisshome-datasets")
    data_mount = f"{data_root}:{data_root}:ro" if data_root.exists() else None

    # Server service
    services["server"] = {
        "build": {
            "context": str(Path.cwd()),
            "dockerfile": str(Path.cwd() / "docker" / "Dockerfile"),
        },
        "volumes": [code_mount, run_mount] + ([data_mount] if data_mount else []),
        "working_dir": "/app",
        "command": base_cmd + ["pipeline.server_app", "--config", f"/run/config.yaml", "--run-dir", "/run", "--host", "0.0.0.0", "--port", str(cfg.orchestration.server_port)],
        "ports": [f"{cfg.orchestration.server_port}:{cfg.orchestration.server_port}"],
    }

    # Clients
    for cid in range(cfg.clients.num_clients):
        services[f"client_{cid}"] = {
            "build": {
                "context": str(Path.cwd()),
                "dockerfile": str(Path.cwd() / "docker" / "Dockerfile"),
            },
            "depends_on": ["server"],
            "volumes": [code_mount, run_mount] + ([data_mount] if data_mount else []),
            "working_dir": "/app",
            "command": base_cmd + [
                "pipeline.client_app",
                "--config",
                "/run/config.yaml",
                "--run-dir",
                "/run",
                "--client-id",
                str(cid),
                "--server-url",
                f"http://server:{cfg.orchestration.server_port}",
            ],
        }

    compose = {
        "services": services,
    }
    return compose


def write_compose(compose: Dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        yaml.safe_dump(compose, f, sort_keys=True)
