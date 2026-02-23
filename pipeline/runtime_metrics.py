"""Lightweight runtime event logging for FL pipeline."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import fcntl  # type: ignore
except Exception:  # pragma: no cover - non-POSIX platforms
    fcntl = None

try:
    import resource  # POSIX only
except Exception:  # pragma: no cover - non-POSIX platforms
    resource = None


def _now_wall() -> float:
    return time.time()


def _now_perf() -> float:
    return time.perf_counter()


def _now_cpu() -> float:
    return time.process_time()


def _get_rss_mb() -> Optional[float]:
    """Return current RSS in MB (best effort)."""
    try:
        with open("/proc/self/statm", "r") as fh:
            parts = fh.read().strip().split()
        if len(parts) >= 2:
            rss_pages = int(parts[1])
            rss_bytes = rss_pages * os.sysconf("SC_PAGE_SIZE")
            return rss_bytes / (1024.0 * 1024.0)
    except Exception:
        pass
    if resource is None:
        return None
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return usage / (1024.0 * 1024.0)
        return usage / 1024.0
    except Exception:
        return None


def _prune_none(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in payload.items() if v is not None}


@dataclass
class RuntimeSpan:
    logger: "RuntimeLogger"
    event: str
    phase: Optional[str] = None
    round_idx: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    _start_wall: float = field(default_factory=_now_wall)
    _start_perf: float = field(default_factory=_now_perf)
    _start_cpu: float = field(default_factory=_now_cpu)

    def __enter__(self) -> "RuntimeSpan":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        error = None
        if exc_type is not None:
            error = f"{exc_type.__name__}: {exc}"
        self.finish(success=exc_type is None, error=error)
        return False

    def finish(self, **extra: Any) -> None:
        if not self.logger.enabled:
            return
        end_wall = _now_wall()
        end_perf = _now_perf()
        end_cpu = _now_cpu()
        duration = max(0.0, end_perf - self._start_perf)
        cpu_time = max(0.0, end_cpu - self._start_cpu)
        cpu_util = (cpu_time / duration) if duration > 0 else None
        rss_mb = _get_rss_mb()
        payload: Dict[str, Any] = {
            "event": self.event,
            "phase": self.phase,
            "round": self.round_idx,
            "ts_start": self._start_wall,
            "ts_end": end_wall,
            "duration_sec": duration,
            "cpu_time_sec": cpu_time,
            "cpu_util": cpu_util,
            "rss_mb": rss_mb,
        }
        if self.extra:
            payload.update(self.extra)
        if extra:
            payload.update(extra)
        self.logger.write(payload)


class RuntimeLogger:
    """Append JSONL runtime events to run_dir/metrics/runtime.jsonl."""

    def __init__(
        self,
        run_dir: Path,
        role: str,
        client_id: Optional[int] = None,
        pipeline: str = "fl",
        enabled: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "metrics" / "runtime.jsonl"
        self.run_id = self._resolve_run_id(self.run_dir)
        self.role = role
        self.client_id = client_id
        self.pipeline = pipeline
        self.enabled = bool(enabled)
        self.pid = os.getpid()

    def span(
        self,
        event: str,
        *,
        phase: Optional[str] = None,
        round_idx: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> RuntimeSpan:
        return RuntimeSpan(self, event=event, phase=phase, round_idx=round_idx, extra=extra or {})

    def log_instant(
        self,
        event: str,
        *,
        phase: Optional[str] = None,
        round_idx: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.enabled:
            return
        now_wall = _now_wall()
        now_cpu = _now_cpu()
        rss_mb = _get_rss_mb()
        payload: Dict[str, Any] = {
            "event": event,
            "phase": phase,
            "round": round_idx,
            "ts_start": now_wall,
            "ts_end": now_wall,
            "duration_sec": 0.0,
            "cpu_time_sec": 0.0,
            "cpu_util": None,
            "rss_mb": rss_mb,
        }
        if extra:
            payload.update(extra)
        self.write(payload)

    def write(self, payload: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        record = {
            "run_id": self.run_id,
            "pipeline": self.pipeline,
            "role": self.role,
            "client_id": self.client_id,
            "pid": self.pid,
        }
        record.update(payload)
        record = _prune_none(record)
        line = json.dumps(record, ensure_ascii=True)
        self._append_line(line)

    def _append_line(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            if fcntl is not None:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX)
                except Exception:
                    pass
            fh.write(line + "\n")
            fh.flush()
            if fcntl is not None:
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                except Exception:
                    pass

    @staticmethod
    def _resolve_run_id(run_dir: Path) -> str:
        marker = run_dir / "run_id.txt"
        try:
            if marker.exists():
                value = marker.read_text().strip()
                if value:
                    return value
        except Exception:
            pass
        return run_dir.name
