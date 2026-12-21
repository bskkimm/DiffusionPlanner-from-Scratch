"""Test fixed-draw checkpoint comparison using an offline synthetic fixture."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from diffusion_planner import DiffusionPlanner, PlannerConfig


def test_fixed_draws_match_for_identical_checkpoints(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        env=env,
    )
    config_path = root / "configs/smoke-model.json"
    model = DiffusionPlanner(PlannerConfig(**json.loads(config_path.read_text())))
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "epoch": 1}, checkpoint)
    output = tmp_path / "comparison.json"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/compare_preflight.py"),
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "validation.json"),
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--checkpoint",
            str(checkpoint),
            "--seeds",
            "7",
            "11",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        env=env,
    )
    report = json.loads(output.read_text())
    assert (
        report["evaluator_sha256"]
        == hashlib.sha256((root / "scripts/compare_preflight.py").read_bytes()).hexdigest()
    )
    first, second = report["results"]
    assert report["samples"] > 0
    assert first["trials"] == second["trials"]
    assert first["mean_loss"] == second["mean_loss"]
