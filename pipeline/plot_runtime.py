"""Generate runtime analysis plots and CSV summary from runtime.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_runtime(path: Path) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    for col in ("duration_sec", "cpu_time_sec", "cpu_util", "rss_mb", "round", "client_id"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _weighted_avg(group: pd.DataFrame, value_col: str, weight_col: str = "duration_sec") -> float:
    if value_col not in group.columns or weight_col not in group.columns:
        return float("nan")
    values = group[value_col]
    weights = group[weight_col].fillna(0.0)
    mask = values.notna() & weights.gt(0)
    if not mask.any():
        return float("nan")
    return float((values[mask] * weights[mask]).sum() / weights[mask].sum())


def _weighted_mean_by(df: pd.DataFrame, group_col: str, value_col: str, weight_col: str) -> pd.Series:
    if value_col not in df.columns or weight_col not in df.columns or group_col not in df.columns:
        return pd.Series(dtype=float)
    valid = df[value_col].notna() & df[weight_col].notna() & df[weight_col].gt(0)
    if not valid.any():
        return pd.Series(dtype=float)
    tmp = df.loc[valid, [group_col, value_col, weight_col]].copy()
    tmp["_weighted"] = tmp[value_col] * tmp[weight_col]
    num = tmp.groupby(group_col)["_weighted"].sum()
    den = tmp.groupby(group_col)[weight_col].sum()
    return num / den


def _ensure_out_dir(run_dir: Path, out_dir: Optional[Path]) -> Path:
    out_dir = out_dir or (run_dir / "metrics" / "plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _plot_cpu_rss_per_phase(df: pd.DataFrame, out_path: Path) -> None:
    phase_df = df[df["phase"].notna()].copy()
    if phase_df.empty:
        return
    phases = phase_df["phase"].dropna().unique().tolist()
    cpu_series = _weighted_mean_by(phase_df, "phase", "cpu_util", "duration_sec")
    rss_series = _weighted_mean_by(phase_df, "phase", "rss_mb", "duration_sec")
    cpu_vals = [float(cpu_series.get(p, float("nan"))) for p in phases]
    rss_vals = [float(rss_series.get(p, float("nan"))) for p in phases]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    x = np.arange(len(phases))
    axes[0].bar(x, cpu_vals, color="#4C78A8")
    axes[0].set_ylabel("CPU util (cores)")
    axes[0].set_title("CPU Utilization per Phase")
    axes[1].bar(x, rss_vals, color="#F58518")
    axes[1].set_ylabel("RSS (MB)")
    axes[1].set_title("RSS per Phase")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(phases, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_client_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    client_train = df[(df["role"] == "client") & (df["event"] == "client_train")].copy()
    if client_train.empty:
        return
    heat = client_train.pivot_table(index="client_id", columns="round", values="duration_sec", aggfunc="mean")
    heat = heat.sort_index(axis=0).sort_index(axis=1)
    data = heat.to_numpy()
    masked = np.ma.masked_invalid(data)

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title("Client Train Duration (s) per Round")
    ax.set_xlabel("Round")
    ax.set_ylabel("Client ID")
    ax.set_xticks(np.arange(heat.shape[1]))
    ax.set_xticklabels([str(int(c)) for c in heat.columns])
    ax.set_yticks(np.arange(heat.shape[0]))
    ax.set_yticklabels([str(int(i)) for i in heat.index])
    fig.colorbar(im, ax=ax, label="Duration (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_server_round_stacked(df: pd.DataFrame, out_path: Path) -> None:
    server = df[(df["role"] == "server") & (df["event"].isin(["aggregation", "server_eval", "save_global"]))].copy()
    if server.empty:
        return
    pivot = server.pivot_table(index="round", columns="event", values="duration_sec", aggfunc="sum", fill_value=0.0)
    pivot = pivot.sort_index()
    rounds = pivot.index.to_list()
    phases = ["aggregation", "server_eval", "save_global"]
    colors = {"aggregation": "#4C78A8", "server_eval": "#54A24B", "save_global": "#E45756"}

    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(rounds))
    for phase in phases:
        values = pivot[phase].to_numpy() if phase in pivot.columns else np.zeros(len(rounds))
        ax.bar(rounds, values, bottom=bottom, label=phase.replace("_", " "))
        bottom = bottom + values
    ax.set_title("Server Round Time Breakdown")
    ax.set_xlabel("Round")
    ax.set_ylabel("Duration (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_summary(df: pd.DataFrame, out_path: Path) -> None:
    rows: List[Dict[str, Any]] = []

    def add_row(scope: str, metric: str, value: Any, unit: str = "", round_idx: Optional[int] = None, client_id: Optional[int] = None):
        rows.append(
            {
                "scope": scope,
                "metric": metric,
                "value": value,
                "unit": unit,
                "round": round_idx,
                "client_id": client_id,
            }
        )

    driver = df[(df["role"] == "driver")]
    run = driver[driver["event"] == "run"]
    if not run.empty:
        add_row("overall", "run_duration_sec", float(run["duration_sec"].iloc[0]), "sec")
    for event in ("data_prep", "compose_up", "compose_down", "compare_baseline"):
        event_df = driver[driver["event"] == event]
        if not event_df.empty:
            add_row("overall", f"{event}_duration_sec", float(event_df["duration_sec"].iloc[0]), "sec")

    client_train = df[(df["role"] == "client") & (df["event"] == "client_train")]
    if not client_train.empty:
        avg_cpu = _weighted_avg(client_train, "cpu_util")
        avg_rss = _weighted_avg(client_train, "rss_mb")
        add_row("overall", "avg_client_cpu_util", avg_cpu, "cores")
        add_row("overall", "avg_client_rss_mb", avg_rss, "mb")
        round_avg = client_train.groupby("round")["duration_sec"].mean()
        if not round_avg.empty:
            add_row("overall", "avg_client_train_time_per_round_sec", float(round_avg.mean()), "sec")
            for r, v in round_avg.items():
                add_row("round", "client_train_avg_duration_sec", float(v), "sec", round_idx=int(r))
        avg_train_by_client = client_train.groupby("client_id")["duration_sec"].mean()
        avg_cpu_by_client = _weighted_mean_by(client_train, "client_id", "cpu_util", "duration_sec")
        avg_rss_by_client = _weighted_mean_by(client_train, "client_id", "rss_mb", "duration_sec")
        client_ids = sorted(set(avg_train_by_client.index) | set(avg_cpu_by_client.index) | set(avg_rss_by_client.index))
        for cid in client_ids:
            if cid in avg_train_by_client.index:
                add_row("client", "client_avg_train_duration_sec", float(avg_train_by_client.loc[cid]), "sec", client_id=int(cid))
            if cid in avg_cpu_by_client.index:
                add_row("client", "client_avg_cpu_util", float(avg_cpu_by_client.loc[cid]), "cores", client_id=int(cid))
            if cid in avg_rss_by_client.index:
                add_row("client", "client_avg_rss_mb", float(avg_rss_by_client.loc[cid]), "mb", client_id=int(cid))
        add_row("overall", "num_clients", int(client_train["client_id"].nunique()), "count")

    server = df[(df["role"] == "server")]
    if not server.empty:
        agg = server[server["event"] == "aggregation"]
        evals = server[server["event"] == "server_eval"]
        saves = server[server["event"] == "save_global"]
        if not agg.empty:
            add_row("overall", "avg_server_aggregation_time_per_round_sec", float(agg.groupby("round")["duration_sec"].mean().mean()), "sec")
        if not evals.empty:
            add_row("overall", "avg_server_eval_time_per_round_sec", float(evals.groupby("round")["duration_sec"].mean().mean()), "sec")
        if not saves.empty:
            add_row("overall", "avg_server_save_global_time_per_round_sec", float(saves.groupby("round")["duration_sec"].mean().mean()), "sec")
        phases = server[server["event"].isin(["aggregation", "server_eval", "save_global"])]
        if not phases.empty:
            per_round_total = phases.groupby("round")["duration_sec"].sum()
            if not per_round_total.empty:
                add_row("overall", "avg_server_round_time_sec", float(per_round_total.mean()), "sec")
                for r, v in per_round_total.items():
                    add_row("round", "server_round_total_duration_sec", float(v), "sec", round_idx=int(r))

    summary = pd.DataFrame(rows)
    summary.to_csv(out_path, index=False)


def generate_runtime_plots(run_dir: Path, out_dir: Optional[Path] = None) -> Path:
    runtime_path = run_dir / "metrics" / "runtime.jsonl"
    if not runtime_path.exists():
        raise FileNotFoundError(f"No runtime.jsonl found at {runtime_path}")

    df = _load_runtime(runtime_path)
    if df.empty:
        raise ValueError(f"No events found in {runtime_path}")

    out_dir = _ensure_out_dir(run_dir, out_dir)
    _plot_cpu_rss_per_phase(df, out_dir / "cpu_rss_per_phase.png")
    _plot_client_heatmap(df, out_dir / "client_train_heatmap.png")
    _plot_server_round_stacked(df, out_dir / "server_round_stacked.png")
    _write_summary(df, run_dir / "metrics" / "runtime_summary.csv")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot runtime analysis from runtime.jsonl")
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory containing metrics/runtime.jsonl")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for plots (default: run_dir/metrics/plots)")
    args = parser.parse_args()

    generate_runtime_plots(args.run_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
