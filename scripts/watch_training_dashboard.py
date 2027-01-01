"""Mirror one training run into a clean four-metric MLflow dashboard run."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path


def find_trainer_pid(checkpoint_dir: Path) -> int | None:
    """Find the local diffusion_planner.train process for this checkpoint tree."""
    identity = checkpoint_dir.name
    for command_path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = command_path.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "diffusion_planner.train" in command and identity in command:
            pid = int(command_path.parent.name)
            if pid != os.getpid():
                return pid
    return None


def latest_metric(client, run_id: str, key: str):
    history = client.get_metric_history(run_id, key)
    return max(history, key=lambda metric: (metric.step, metric.timestamp)) if history else None


def format_duration(seconds: float) -> str:
    hours = max(0.0, seconds) / 3600
    if hours >= 24:
        days, remainder = divmod(hours, 24)
        return f"{int(days)} d {remainder:.1f} h"
    return f"{hours:.1f} h"


def estimate_live_progress(
    metrics,
    source_tags,
    dashboard_tags,
    completed: int,
    trainer_pid: int | None,
    completed_metric,
    now: float | None = None,
) -> tuple[float, float]:
    """Advance elapsed and remaining time between epoch updates without new metrics."""
    active_seconds = float(
        metrics.get(
            "active_seconds",
            source_tags.get(
                "dashboard.active_seconds", dashboard_tags.get("dashboard.active_seconds", 0.0)
            ),
        )
    )
    remaining_seconds = float(
        metrics.get(
            "remaining_seconds",
            source_tags.get(
                "dashboard.remaining_seconds",
                dashboard_tags.get("dashboard.remaining_seconds", 0.0),
            ),
        )
    )
    if trainer_pid is None:
        return active_seconds, remaining_seconds

    dashboard_completed = int(dashboard_tags.get("dashboard.completed_epochs", -1))
    if completed > dashboard_completed and completed_metric and completed_metric.step == completed:
        anchor = completed_metric.timestamp / 1000
    else:
        updated_at = dashboard_tags.get("dashboard.updated_at")
        anchor = (
            datetime.fromisoformat(updated_at).timestamp() if updated_at else (now or time.time())
        )
        active_seconds = float(dashboard_tags.get("dashboard.active_seconds", active_seconds))
        remaining_seconds = float(
            dashboard_tags.get("dashboard.remaining_seconds", remaining_seconds)
        )
    age = max(0.0, (now or time.time()) - anchor)
    return active_seconds + age, max(0.0, remaining_seconds - age)


def load_dashboard_settings(
    checkpoint_dir: Path, source_tags: dict[str, str], open_loop_seed: int | None
) -> tuple[int, int, float]:
    """Read the monitored seed and prediction horizon from the training recipe."""
    session_files = sorted(
        checkpoint_dir.glob("session-*.json"), key=lambda path: path.stat().st_mtime
    )
    recipe = {}
    if session_files:
        session = json.loads(session_files[-1].read_text(encoding="utf-8"))
        recipe = session.get("recipe", {})
    monitor = recipe.get("open_loop_monitor", {})
    model = recipe.get("model", {})
    seeds = monitor.get("seeds", [])
    seed = open_loop_seed
    if seed is None:
        seed = int(source_tags.get("dashboard.open_loop_seed", seeds[0] if seeds else 17))
    steps = int(source_tags.get("dashboard.future_steps", model.get("future_len", 80)))
    sample_rate_hz = float(source_tags.get("dashboard.sample_rate_hz", 10.0))
    if steps < 1 or sample_rate_hz <= 0:
        raise ValueError("dashboard prediction steps and sample rate must be positive")
    return seed, steps, sample_rate_hz


def get_or_create_dashboard_run(client, source_run):
    """Return the clean companion run, creating it once for the source run."""
    dashboard_run_id = source_run.data.tags.get("dashboard.clean_run_id")
    if dashboard_run_id:
        return client.get_run(dashboard_run_id)

    source_name = source_run.data.tags.get("mlflow.runName", "Training")
    created = client.create_run(
        source_run.info.experiment_id,
        tags={
            "mlflow.runName": f"{source_name} — metrics dashboard",
            "dashboard.source_run_id": source_run.info.run_id,
            "dashboard.primary_metrics": "training_loss,validation_loss,ade_m,fde_m",
        },
    )
    for key, value in source_run.data.params.items():
        client.log_param(created.info.run_id, key, value)
    client.set_tag(source_run.info.run_id, "dashboard.clean_run_id", created.info.run_id)
    return created


def refresh_dashboard(
    client, source_run_id: str, checkpoint_dir: Path, open_loop_seed: int | None
) -> tuple[str, str]:
    """Refresh a separate run containing only loss, validation loss, ADE, and FDE."""
    source = client.get_run(source_run_id)
    dashboard = get_or_create_dashboard_run(client, source)
    metrics = source.data.metrics
    tags = source.data.tags
    open_loop_seed, future_steps, sample_rate_hz = load_dashboard_settings(
        checkpoint_dir, tags, open_loop_seed
    )
    completed_metric = latest_metric(client, source_run_id, "completed_epochs")
    completed = int(metrics.get("completed_epochs", tags.get("dashboard.completed_epochs", 0)))
    total = int(metrics.get("total_epochs", tags.get("dashboard.total_epochs", 150)))
    trainer_pid = find_trainer_pid(checkpoint_dir) if source.info.status == "RUNNING" else None
    active_seconds, remaining_seconds = estimate_live_progress(
        metrics,
        tags,
        dashboard.data.tags,
        completed,
        trainer_pid,
        completed_metric,
    )

    sources = {
        "training_loss": "loss",
        "validation_loss": "validation_loss",
        "ade_m": f"open_loop_seed_{open_loop_seed}_all_ade_m",
        "fde_m": f"open_loop_seed_{open_loop_seed}_all_fde_m",
    }
    primary = {}
    for alias, key in sources.items():
        value = metrics.get(key, metrics.get(alias))
        if value is None:
            continue
        primary[alias] = value
        history = client.get_metric_history(dashboard.info.run_id, alias)
        last_step = max((sample.step for sample in history), default=-1)
        if completed > last_step:
            client.log_metric(dashboard.info.run_id, alias, value, step=completed)

    if trainer_pid is not None:
        status = f"running; trainer PID {trainer_pid} detected"
        activity = (
            f"currently working on epoch {completed + 1}" if completed < total else "finalizing"
        )
    elif source.info.status == "RUNNING":
        status = "MLflow run is marked running, but no matching trainer process was detected"
        activity = "current training activity is unconfirmed"
    else:
        status = source.info.status.lower()
        activity = "no epoch is currently running"

    latest_checkpoint = checkpoint_dir / "latest.pt"
    epoch_files = sorted((checkpoint_dir / "epochs").glob("epoch-*.pt"))
    checkpoint_epoch = completed
    if epoch_files:
        match = re.fullmatch(r"epoch-(\d{6})", epoch_files[-1].stem)
        if match:
            checkpoint_epoch = int(match.group(1))

    params = source.data.params
    current_time = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    loss_text = (
        f"train loss {primary['training_loss']:.5f}"
        if "training_loss" in primary
        else "train loss pending"
    )
    validation_text = (
        f"validation loss {primary['validation_loss']:.5f}"
        if "validation_loss" in primary
        else "validation loss pending"
    )
    ade_text = f"ADE {primary['ade_m']:.3f} m" if "ade_m" in primary else "ADE pending"
    fde_text = f"FDE {primary['fde_m']:.3f} m" if "fde_m" in primary else "FDE pending"
    epoch_seconds = float(metrics.get("epoch_seconds", tags.get("dashboard.epoch_seconds", 0.0)))
    description = "\n".join(
        [
            f"Diffusion Planner full-data training — {total} epochs",
            f"Status: {status}. Seed {params.get('seed', '7')}; "
            f"{params.get('precision', 'fp32')}; batch size {params.get('batch_size', '16')}; "
            f"{params.get('optimizer', 'AdamW')} lr "
            f"{params.get('learning_rate', params.get('lr', '0.0001'))}.",
            f"Completed: {completed}/{total} epochs ({100 * completed / total:.1f}%); {activity}.",
            f"Primary metrics: {loss_text}; {validation_text}; {ade_text}; {fde_text}. "
            f"ADE averages all {future_steps} target points; FDE uses the final point "
            f"({future_steps / sample_rate_hz:g}-second horizon; seed {open_loop_seed}).",
            f"Elapsed active time: {format_duration(active_seconds)}; "
            f"last epoch {epoch_seconds / 60:.1f} min; "
            f"estimated time remaining {format_duration(remaining_seconds)} (provisional).",
            f"Latest checkpoint: {latest_checkpoint} (epoch {checkpoint_epoch}).",
            f"Dashboard refreshed: {current_time}.",
            f"Source training run: {source_run_id}.",
        ]
    )
    client.set_tag(dashboard.info.run_id, "mlflow.note.content", description)
    for key, value in {
        "dashboard.updated_at": current_time,
        "dashboard.completed_epochs": str(completed),
        "dashboard.current_epoch": str(completed + 1 if trainer_pid else completed),
        "dashboard.open_loop_seed": str(open_loop_seed),
        "dashboard.future_steps": str(future_steps),
        "dashboard.sample_rate_hz": str(sample_rate_hz),
        "dashboard.trainer_detected": str(trainer_pid is not None).lower(),
        "dashboard.trainer_pid": str(trainer_pid or "none"),
        "dashboard.total_epochs": str(total),
        "dashboard.active_seconds": str(active_seconds),
        "dashboard.remaining_seconds": str(remaining_seconds),
        "dashboard.epoch_seconds": str(
            metrics.get("epoch_seconds", tags.get("dashboard.epoch_seconds", 0.0))
        ),
    }.items():
        client.set_tag(dashboard.info.run_id, key, value)

    source_description = source.data.tags.get("mlflow.note.content", "")
    dashboard_link_line = f"Metrics-only dashboard run: {dashboard.info.run_id}."
    if dashboard_link_line not in source_description:
        source_description = f"{dashboard_link_line}\n{source_description}".strip()
        client.set_tag(source_run_id, "mlflow.note.content", source_description)
    if source.info.status != "RUNNING":
        client.set_terminated(dashboard.info.run_id, status=source.info.status)
    return dashboard.info.run_id, description


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow-uri", required=True)
    parser.add_argument("--run-id", required=True, help="source training run ID")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--open-loop-seed", type=int, help="override the first seed in the training recipe"
    )
    parser.add_argument("--refresh-seconds", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.refresh_seconds <= 0:
        parser.error("refresh-seconds must be positive")

    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=args.mlflow_uri)
    while True:
        dashboard_run_id, description = refresh_dashboard(
            client, args.run_id, args.checkpoint_dir, args.open_loop_seed
        )
        print(f"Dashboard run: {dashboard_run_id}\n{description}", flush=True)
        if args.once or client.get_run(args.run_id).info.status != "RUNNING":
            return
        time.sleep(args.refresh_seconds)


if __name__ == "__main__":
    main()
