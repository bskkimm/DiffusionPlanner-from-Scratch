import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("workers", "decay"), [(0, False), (1, False), (0, True)])
def test_mid_epoch_resume_matches_uninterrupted(tmp_path, workers, decay):
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
            "--config",
            str(ROOT / "configs/smoke-model.json"),
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
    )
    # Distinct scenes ensure a wrong cursor or shuffled order changes the result.
    source = tmp_path / "train-0.npz"
    with np.load(source) as data:
        original = {key: data[key].copy() for key in data.files}
    names = []
    for index in range(6):
        item = {key: value.copy() for key, value in original.items()}
        item["ego_agent_future"][:, 0] += index * 0.1
        name = f"vary-{index}.npz"
        np.savez(tmp_path / name, **item)
        names.append(name)
    (tmp_path / "train.json").write_text(json.dumps(names))
    accumulation = 1 if workers == 0 else 2
    command = [
        "--data-dir",
        str(tmp_path),
        "--manifest",
        str(tmp_path / "train.json"),
        "--val-manifest",
        str(tmp_path / "validation.json"),
        "--config",
        str(ROOT / "configs/smoke-model.json"),
        "--epochs",
        "2",
        "--batch-size",
        "1",
        "--workers",
        str(workers),
        "--augment",
        "--checkpoint-steps",
        "1",
        "--warmup-steps",
        "5",
        "--accumulation-steps",
        str(accumulation),
    ]
    if workers:
        command += ["--persistent-workers"]
    if decay:
        command += ["--decay-steps", "5", "--min-lr-factor", "0.2"]
    crash_code = """import os, signal
import diffusion_planner.train as train
original = train.save_checkpoint
def crashing(*args, **kwargs):
    original(*args, **kwargs)
    if kwargs.get("progress") is not None: os.killpg(os.getpgrp(), signal.SIGKILL)
train.save_checkpoint = crashing
train.main()
"""
    partial = subprocess.run(
        [
            sys.executable,
            "-c",
            crash_code,
            *command,
            "--output",
            str(tmp_path / "partial"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        start_new_session=True,
    )
    assert partial.returncode == -9, partial.stderr
    state = torch.load(tmp_path / "partial/latest.pt", map_location="cpu", weights_only=False)
    assert state["progress"]["samples"] == accumulation
    from diffusion_planner.training import load_checkpoint

    dummy = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(dummy.parameters())
    with pytest.raises(ValueError, match="partial-epoch checkpoint"):
        load_checkpoint(
            tmp_path / "partial/latest.pt", dummy, optimizer, identity=state["identity"]
        )
    changed = command.copy()
    changed[changed.index("--checkpoint-steps") + 1] = "2"
    mismatch = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.train",
            *changed,
            "--output",
            str(tmp_path / "partial"),
            "--resume",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert mismatch.returncode != 0 and "identity" in mismatch.stderr
    if decay:
        changed_decay = command.copy()
        changed_decay[changed_decay.index("--decay-steps") + 1] = "6"
        mismatch = subprocess.run(
            [
                sys.executable,
                "-m",
                "diffusion_planner.train",
                *changed_decay,
                "--output",
                str(tmp_path / "partial"),
                "--resume",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert mismatch.returncode != 0 and "identity" in mismatch.stderr
    subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.train",
            *command,
            "--output",
            str(tmp_path / "partial"),
            "--resume",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.train",
            *command,
            "--output",
            str(tmp_path / "full"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    a = torch.load(tmp_path / "partial/latest.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "full/latest.pt", map_location="cpu", weights_only=False)
    assert a["progress"] is None and a["epoch"] == b["epoch"] == 2
    assert a["scheduler"] == b["scheduler"]
    if decay:
        assert a["scheduler"]["last_epoch"] == 12
        assert a["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.00002)
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    if a["cuda_rng"] is not None:
        assert all(torch.equal(x, y) for x, y in zip(a["cuda_rng"], b["cuda_rng"], strict=True))
    assert a["python_rng"] == b["python_rng"]
    assert np.array_equal(a["numpy_rng"][1], b["numpy_rng"][1])
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    for key in a["optimizer"]["state"]:
        for name, value in a["optimizer"]["state"][key].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    value, b["optimizer"]["state"][key][name], rtol=0, atol=0
                )
            else:
                assert value == b["optimizer"]["state"][key][name]
    for group in ("model", "ema"):
        for key in a[group]:
            torch.testing.assert_close(a[group][key], b[group][key], rtol=0, atol=0)


def test_killed_checkpoint_write_preserves_previous_file(tmp_path):
    from diffusion_planner.training import save_checkpoint

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "latest.pt"
    save_checkpoint(path, model, optimizer, epoch=1, identity="fixture")
    before = path.read_bytes()
    crash_code = """import os, signal, sys, torch
from diffusion_planner.training import save_checkpoint
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.AdamW(model.parameters())
def killed_save(state, stream):
    stream.write(b"partial checkpoint")
    stream.flush()
    os.fsync(stream.fileno())
    os.killpg(os.getpgrp(), signal.SIGKILL)
torch.save = killed_save
save_checkpoint(sys.argv[1], model, optimizer, epoch=2, identity="fixture")
"""
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))
    killed = subprocess.run(
        [sys.executable, "-c", crash_code, str(path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        start_new_session=True,
    )
    assert killed.returncode == -9
    assert path.read_bytes() == before
    assert list(tmp_path.glob(".checkpoint-*"))  # SIGKILL cannot run Python cleanup.
