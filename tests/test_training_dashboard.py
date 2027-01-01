import json
from datetime import datetime, timezone
from types import SimpleNamespace

from diffusion_planner.train import select_primary_open_loop_metrics
from scripts.watch_training_dashboard import estimate_live_progress, load_dashboard_settings


def test_live_progress_advances_from_dashboard_tags_without_metric_history():
    now = datetime(2027, 1, 1, 12, 2, tzinfo=timezone.utc).timestamp()
    active, remaining = estimate_live_progress(
        {"active_seconds": 3600.0, "remaining_seconds": 7200.0},
        {},
        {
            "dashboard.completed_epochs": "63",
            "dashboard.updated_at": "2027-01-01T12:00:00+00:00",
            "dashboard.active_seconds": "3600.0",
            "dashboard.remaining_seconds": "7200.0",
        },
        completed=63,
        trainer_pid=123,
        completed_metric=None,
        now=now,
    )

    assert active == 3720.0
    assert remaining == 7080.0


def test_live_progress_anchors_to_newly_completed_epoch_metric():
    now = datetime(2027, 1, 1, 12, 2, tzinfo=timezone.utc).timestamp()
    active, remaining = estimate_live_progress(
        {"active_seconds": 4000.0, "remaining_seconds": 5000.0},
        {},
        {
            "dashboard.completed_epochs": "63",
            "dashboard.updated_at": "2027-01-01T11:50:00+00:00",
            "dashboard.active_seconds": "3600.0",
            "dashboard.remaining_seconds": "7200.0",
        },
        completed=64,
        trainer_pid=123,
        completed_metric=SimpleNamespace(step=64, timestamp=(now - 30) * 1000),
        now=now,
    )

    assert active == 4030.0
    assert remaining == 4970.0


def test_dashboard_settings_follow_training_recipe(tmp_path):
    (tmp_path / "session-0001.json").write_text(
        json.dumps(
            {
                "recipe": {
                    "model": {"future_len": 72},
                    "open_loop_monitor": {"seeds": [42, 17]},
                }
            }
        ),
        encoding="utf-8",
    )

    assert load_dashboard_settings(tmp_path, {}) == (42, 72, 10.0)
    assert load_dashboard_settings(tmp_path, {"dashboard.open_loop_seed": "17"}) == (
        17,
        72,
        10.0,
    )


def test_primary_open_loop_metrics_accept_integer_seed():
    metrics = {"17": {"all": {"ade_m": 1.2, "fde_m": 3.4}}}

    assert select_primary_open_loop_metrics(metrics, 17) == {"ade_m": 1.2, "fde_m": 3.4}
