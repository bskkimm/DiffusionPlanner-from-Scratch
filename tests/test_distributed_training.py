"""CPU distributed smoke and epoch recovery."""

import fcntl
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace

import numpy as np
import torch
from test_model import config


def test_two_rank_resume_and_empty_neighbor_masks(tmp_path):
    cfg = replace(config(), future_len=21)
    for i in range(6):
        neighbor_future = np.zeros((cfg.predicted_neighbor_num, cfg.future_len, 3), dtype="float32")
        if i % 2:
            neighbor_future[0, :2] = 1
        np.savez(
            tmp_path / f"{i}.npz",
            ego_current_state=np.array([0, 0, 1, 0, 3, 0, 0, 0, 0, 0], dtype="float32"),
            ego_agent_future=np.full((cfg.future_len, 3), i + 1, dtype="float32"),
            neighbor_agents_past=np.ones((cfg.agent_num, cfg.time_len, 11), dtype="float32"),
            neighbor_agents_future=neighbor_future,
            static_objects=np.ones((cfg.static_objects_num, 10), dtype="float32"),
            lanes=np.ones((cfg.lane_num, cfg.lane_len, 12), dtype="float32"),
            lanes_speed_limit=np.ones((cfg.lane_num, 1), dtype="float32"),
            lanes_has_speed_limit=np.ones((cfg.lane_num, 1), dtype="bool"),
            route_lanes=np.ones((cfg.route_num, cfg.lane_len, 12), dtype="float32"),
        )
    (tmp_path / "manifest.json").write_text(json.dumps([f"{i}.npz" for i in range(6)]))
    with np.load(tmp_path / "0.npz") as sample:
        validation = {name: sample[name].copy() for name in sample.files}
    validation["ego_agent_future"] += 0.25
    np.savez(tmp_path / "validation.npz", **validation)
    (tmp_path / "validation.json").write_text(json.dumps(["validation.npz"]))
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
        "--augment",
        "--accumulation-steps",
        "2",
        "--precision",
        "bf16",
        "--val-manifest",
        str(tmp_path / "validation.json"),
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
    assert "validation_loss=" in first.stdout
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
    leaked = base.copy()
    leaked[leaked.index(str(tmp_path / "validation.json"))] = str(tmp_path / "manifest.json")
    result = subprocess.run(
        leaked + ["--output", str(tmp_path / "leaked"), "--epochs", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0 and "identical files" in result.stderr
    (tmp_path / "mlflow.py").write_text("""
import json, os
def record(kind, payload):
    with open(os.environ["TRACK_LOG"], "a") as stream:
        stream.write(json.dumps([os.environ["RANK"], kind, payload]) + "\\n")
def set_tracking_uri(uri): record("uri", uri)
def set_experiment(name): pass
def start_run(): pass
def log_params(params): record("params", params)
def log_metrics(metrics, step): record("metrics", [metrics, step])
def set_tags(tags): record("tags", tags)
def log_artifact(path, artifact_path=None): record("artifact", artifact_path)
def end_run(status): record("end", status)
""")
    tracking_env = dict(
        env,
        PYTHONPATH=str(tmp_path) + os.pathsep + env.get("PYTHONPATH", ""),
        TRACK_LOG=str(tmp_path / "tracking.jsonl"),
    )
    subprocess.run(
        base + ["--output", str(tmp_path / "tracked"), "--epochs", "1", "--mlflow-uri", "fake"],
        env=tracking_env,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    tracking = [json.loads(line) for line in (tmp_path / "tracking.jsonl").read_text().splitlines()]
    assert all(row[0] == "0" for row in tracking)
    assert any(row[1] == "metrics" and "validation_loss" in row[2][0] for row in tracking)
    assert any(row[1:] == ["end", "FINISHED"] for row in tracking)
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


def test_distributed_timeout_must_be_positive(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.distributed_train",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            "unused",
            "--output",
            str(tmp_path / "run"),
            "--epochs",
            "1",
            "--distributed-timeout-seconds",
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0
    assert "distributed timeout must be positive" in result.stderr


def test_ddp_accumulation_synchronizes_early_only_parameters(tmp_path):
    script = tmp_path / "unused_probe.py"
    script.write_text("""
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.early = torch.nn.Parameter(torch.tensor(1.0))
        self.late = torch.nn.Parameter(torch.tensor(1.0))
    def forward(self, early, coefficient):
        return self.early * coefficient if early else self.late * coefficient

dist.init_process_group("gloo")
model = Toy()
wrapped = DistributedDataParallel(model, find_unused_parameters=True)
rank = dist.get_rank()
with wrapped.no_sync():
    wrapped(True, torch.tensor(float(rank + 1))).backward()
wrapped(False, torch.tensor(1.0)).backward()
assert torch.allclose(model.early.grad, torch.tensor(1.5)), (rank, model.early.grad)
assert torch.allclose(model.late.grad, torch.tensor(1.0)), (rank, model.late.grad)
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
