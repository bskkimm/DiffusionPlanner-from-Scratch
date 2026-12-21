import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from diffusion_planner import DiffusionPlanner, PlannerConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "compare_open_loop", ROOT / "scripts/compare_open_loop.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_group_names_are_unique_and_safe():
    assert module.parse_groups(["validation=data/list.json"]) == {
        "validation": Path("data/list.json")
    }
    with pytest.raises(ValueError, match="unique safe"):
        module.parse_groups(["v=a", "v=b"])
    with pytest.raises(ValueError, match="unique safe"):
        module.parse_groups(["../outside=a"])


def test_fixed_noise_comparison_of_identical_checkpoints(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))
    config_path = ROOT / "configs/smoke-model.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
            "--config",
            str(config_path),
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    config = PlannerConfig(**json.loads(config_path.read_text()))
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "model": DiffusionPlanner(config).state_dict(),
            "epoch": 3,
            "identity": "fixture",
            "progress": {"updates": 5},
        },
        checkpoint,
    )
    output = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/compare_open_loop.py"),
            "--data-dir",
            str(tmp_path),
            "--group",
            f"validation={tmp_path / 'validation.json'}",
            "--checkpoint",
            str(checkpoint),
            "--checkpoint",
            str(checkpoint),
            "--config",
            str(config_path),
            "--output",
            str(output),
            "--batch-size",
            "2",
            "--steps",
            "2",
            "--seeds",
            "17",
            "42",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(output.read_text())
    assert report["protocol"] == "fixed_noise_open_loop_not_official_nuplan"
    first, second = report["results"]
    assert first["trials"] == second["trials"]
    assert first["epoch"] == 3
    assert first["updates_in_epoch"] == 5 and first["training_identity"] == "fixture"
    assert report["groups"]["validation"]["samples"] == 2
    for trial in first["trials"]["validation"].values():
        assert trial["all"]["count"] == 2
        assert trial["all"]["ade_m"] >= 0 and trial["all"]["fde_m"] >= 0
