"""CPU distributed smoke and epoch recovery."""

import fcntl
import json
import os
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import torch
from test_model import config


def test_two_rank_resume_and_empty_neighbor_masks(tmp_path):
    cfg = config()
    for i in range(4):
        neighbor_future = np.zeros((cfg.predicted_neighbor_num, cfg.future_len, 3), dtype="float32")
        if i % 2:
            neighbor_future[0, :2] = 1
        np.savez(
            tmp_path / f"{i}.npz",
            ego_current_state=np.ones(10, dtype="float32"),
            ego_agent_future=np.full((cfg.future_len, 3), i + 1, dtype="float32"),
            neighbor_agents_past=np.ones((cfg.agent_num, cfg.time_len, 11), dtype="float32"),
            neighbor_agents_future=neighbor_future,
            static_objects=np.ones((cfg.static_objects_num, 10), dtype="float32"),
            lanes=np.ones((cfg.lane_num, cfg.lane_len, 12), dtype="float32"),
            lanes_speed_limit=np.ones((cfg.lane_num, 1), dtype="float32"),
            lanes_has_speed_limit=np.ones((cfg.lane_num, 1), dtype="bool"),
            route_lanes=np.ones((cfg.route_num, cfg.lane_len, 12), dtype="float32"),
        )
    (tmp_path / "manifest.json").write_text(json.dumps([f"{i}.npz" for i in range(4)]))
    (tmp_path / "config.json").write_text(json.dumps(asdict(cfg)))
    base = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "-m",
        "diffusion_planner.distributed_train",
        "--data-dir",
        str(tmp_path),
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--config",
        str(tmp_path / "config.json"),
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1")

    def run(output, epochs, *extra):
        return subprocess.run(
            base + ["--output", str(output), "--epochs", str(epochs), *extra],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )

    first = run(tmp_path / "resume", 1)
    assert "remaining_seconds=" in first.stdout and "finish=" in first.stdout
    run(tmp_path / "resume", 2, "--resume")
    run(tmp_path / "full", 2)
    a = torch.load(tmp_path / "resume" / "latest.pt", weights_only=False)
    b = torch.load(tmp_path / "full" / "latest.pt", weights_only=False)
    assert a["world_size"] == 2 and len(a["rank_rng"]) == 2
    assert not torch.equal(a["rank_rng"][0]["torch"], a["rank_rng"][1]["torch"])
    for key in ("model", "ema"):
        for name, value in a[key].items():
            torch.testing.assert_close(value, b[key][name], rtol=0, atol=0)
    assert a["scheduler"] == b["scheduler"]
    (tmp_path / "bad.json").write_text(json.dumps(["../outside.npz"]))
    invalid = base.copy()
    invalid[invalid.index(str(tmp_path / "manifest.json"))] = str(tmp_path / "bad.json")
    failed = subprocess.run(
        invalid + ["--output", str(tmp_path / "bad"), "--epochs", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert failed.returncode != 0
    assert "manifest paths must be relative" in failed.stderr
    assert not (tmp_path / "bad" / "latest.pt").exists()
    with (tmp_path / "resume" / ".distributed.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = subprocess.run(
            base + ["--output", str(tmp_path / "resume"), "--epochs", "3", "--resume"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert locked.returncode != 0
        assert "another distributed run owns the output directory" in locked.stderr


def test_ddp_loss_forward_synchronizes_gradients(tmp_path):
    script = tmp_path / "gradient_probe.py"
    script.write_text("""
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from diffusion_planner.distributed_train import LossForward

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
    def diffusion_loss(self, inputs, ego, neighbors, mask):
        return {"ego_planning_loss": (self.weight - ego).square().mean(),
                "neighbor_prediction_loss": self.weight * 0}

dist.init_process_group("gloo")
model = Toy()
wrapped = DistributedDataParallel(LossForward(model))
target = torch.tensor([float(dist.get_rank() * 2)])
loss = wrapped({}, target, None, None)["ego_planning_loss"]
loss.backward()
# Local derivatives are +2 and -2; DDP averages them to zero on both ranks.
assert torch.allclose(model.weight.grad, torch.tensor(0.0))
dist.destroy_process_group()
""")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(script),
        ],
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_distributed_ranks_reject_different_dataset_identities(tmp_path):
    script = tmp_path / "identity_probe.py"
    script.write_text(
        "import os\n"
        "import diffusion_planner.distributed_train as trainer\n"
        "trainer.dataset_identity = lambda *a, **kw: os.environ['RANK']\n"
        "trainer.main()\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(script),
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "unused.json"),
            "--output",
            str(tmp_path / "output"),
            "--epochs",
            "1",
        ],
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "dataset or recipe differs across distributed ranks" in result.stderr
    assert not (tmp_path / "output" / "latest.pt").exists()
