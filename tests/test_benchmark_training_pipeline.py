import json
import os
import subprocess
import sys
from pathlib import Path


def test_augmented_training_benchmark_on_synthetic_data(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
            "--config",
            str(root / "configs/smoke-model.json"),
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    output = tmp_path / "benchmark.json"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/benchmark_training_pipeline.py"),
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "train.json"),
            "--config",
            str(root / "configs/smoke-model.json"),
            "--output",
            str(output),
            "--augment",
            "--batch-size",
            "2",
            "--warmup",
            "1",
            "--steps",
            "2",
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(output.read_text())
    assert report["samples"] == 4
    assert report["samples_per_second"] > 0
    assert report["augment"] and report["ema"]
    assert "excludes dataset hash" in report["scope"]
