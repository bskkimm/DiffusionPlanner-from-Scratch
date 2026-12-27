import random

import pytest
import torch

from diffusion_planner.training import load_checkpoint, save_checkpoint


def test_checkpoint_restores_model_optimizer_and_rng(tmp_path):
    torch.manual_seed(123)
    random.seed(123)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, epoch=1, identity="data-a")
    expected_output = model(torch.ones(1, 2)).detach().clone()
    expected_random = torch.rand(2)
    expected_python = random.random()
    with torch.no_grad():
        model.weight.zero_()
    assert load_checkpoint(path, model, optimizer, identity="data-a") == 1
    torch.testing.assert_close(model(torch.ones(1, 2)), expected_output)
    torch.testing.assert_close(torch.rand(2), expected_random)
    assert random.random() == expected_python
    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(path, model, optimizer, identity="data-b")


def test_training_step_updates_planner():
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner
    from diffusion_planner.training import train_step

    torch.manual_seed(10)
    cfg = config()
    model = DiffusionPlanner(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.decoder.final_layer.proj[-1].weight.detach().clone()
    losses = train_step(
        model,
        optimizer,
        inputs(cfg),
        torch.randn(2, cfg.future_len, 4),
        torch.randn(2, cfg.predicted_neighbor_num, cfg.future_len, 4),
        torch.zeros(2, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool),
    )
    assert all(torch.isfinite(value) for value in losses.values())
    assert not torch.equal(before, model.decoder.final_layer.proj[-1].weight)


def test_resume_matches_uninterrupted_training(tmp_path):
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner
    from diffusion_planner.training import train_step

    torch.set_num_threads(1)
    cfg = config()
    torch.manual_seed(42)
    batch = inputs(cfg, batch=1)
    ego = torch.randn(1, cfg.future_len, 4)
    neighbors = torch.randn(1, cfg.predicted_neighbor_num, cfg.future_len, 4)
    mask = torch.zeros(1, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool)
    model = DiffusionPlanner(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_step(model, optimizer, batch, ego, neighbors, mask)
    save_checkpoint(tmp_path / "epoch.pt", model, optimizer, epoch=1, identity="same")
    train_step(model, optimizer, batch, ego, neighbors, mask)
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    resumed = DiffusionPlanner(cfg)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
    load_checkpoint(tmp_path / "epoch.pt", resumed, resumed_optimizer, identity="same")
    train_step(resumed, resumed_optimizer, batch, ego, neighbors, mask)
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_dataset_identity_detects_changed_sample(tmp_path):
    import json

    from diffusion_planner.training import dataset_identity

    (tmp_path / "a.npz").write_bytes(b"one")
    manifest = tmp_path / "list.json"
    manifest.write_text(json.dumps(["a.npz"]))
    first = dataset_identity(tmp_path, manifest, {"lr": 0.1})
    (tmp_path / "a.npz").write_bytes(b"two")
    assert dataset_identity(tmp_path, manifest, {"lr": 0.1}) != first
    assert dataset_identity(tmp_path, manifest, {"lr": 0.2}) != first


def test_training_cli_runs_and_resumes(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from dataclasses import asdict

    import numpy as np
    from test_model import config

    cfg = config()
    np.savez(
        tmp_path / "sample.npz",
        ego_current_state=np.ones(10, dtype="float32"),
        ego_agent_future=np.ones((cfg.future_len, 3), dtype="float32"),
        neighbor_agents_past=np.ones((cfg.agent_num, cfg.time_len, 11), dtype="float32"),
        neighbor_agents_future=np.ones(
            (cfg.predicted_neighbor_num, cfg.future_len, 3), dtype="float32"
        ),
        static_objects=np.ones((cfg.static_objects_num, 10), dtype="float32"),
        lanes=np.ones((cfg.lane_num, cfg.lane_len, 12), dtype="float32"),
        lanes_speed_limit=np.ones((cfg.lane_num, 1), dtype="float32"),
        lanes_has_speed_limit=np.ones((cfg.lane_num, 1), dtype="bool"),
        route_lanes=np.ones((cfg.route_num, cfg.lane_len, 12), dtype="float32"),
    )
    (tmp_path / "list.json").write_text(json.dumps(["sample.npz"]))
    with np.load(tmp_path / "sample.npz") as sample:
        validation_data = {name: sample[name].copy() for name in sample.files}
    validation_data["ego_agent_future"] += 0.2
    np.savez(tmp_path / "validation.npz", **validation_data)
    (tmp_path / "validation.json").write_text(json.dumps(["validation.npz"]))
    (tmp_path / "config.json").write_text(json.dumps(asdict(cfg)))
    cmd = [
        sys.executable,
        "-m",
        "diffusion_planner.train",
        "--data-dir",
        str(tmp_path),
        "--manifest",
        str(tmp_path / "list.json"),
        "--val-manifest",
        str(tmp_path / "validation.json"),
        "--config",
        str(tmp_path / "config.json"),
        "--output",
        str(tmp_path / "run"),
        "--epochs",
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    import fcntl

    (tmp_path / "run").mkdir()
    with (tmp_path / "run" / ".distributed.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for extra in ([], ["--resume"]):
            locked = subprocess.run(cmd + ["1", *extra], env=env, capture_output=True, text=True)
            assert locked.returncode != 0
            assert "another training run owns the output directory" in locked.stderr
            assert not (tmp_path / "run" / "latest.pt").exists()
            assert not list((tmp_path / "run").glob("session-*.json"))

    first = subprocess.run(cmd + ["1"], check=True, env=env, capture_output=True, text=True)
    assert "validation_loss=" in first.stdout
    monitored = cmd.copy()
    monitored[monitored.index(str(tmp_path / "run"))] = str(tmp_path / "open-loop")
    monitor_result = subprocess.run(
        monitored
        + [
            "1",
            "--open-loop-manifest",
            str(tmp_path / "validation.json"),
            "--open-loop-seeds",
            "17",
            "42",
            "--open-loop-steps",
            "2",
            "--open-loop-batch-size",
            "1",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert "open_loop_metrics=" in monitor_result.stdout
    monitor_session = json.loads(
        next((tmp_path / "open-loop").glob("session-*.json")).read_text()
    )
    assert monitor_session["recipe"]["open_loop_monitor"]["seeds"] == [17, 42]
    assert monitor_session["recipe"]["open_loop_monitor"]["steps"] == 2

    fixed = cmd.copy()
    fixed[fixed.index(str(tmp_path / "run"))] = str(tmp_path / "fixed-validation")
    fixed_result = subprocess.run(
        fixed
        + [
            "2",
            "--validation-seed",
            "17",
            "--retain-every-epochs",
            "2",
            "--retain-first-epochs",
            "1",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert fixed_result.stdout.count("validation_seed=17") == 2
    fixed_session = json.loads(
        next((tmp_path / "fixed-validation").glob("session-*.json")).read_text()
    )
    assert fixed_session["recipe"]["validation_seed"] == 17
    assert fixed_session["retain_every_epochs"] == 2
    assert fixed_session["retain_first_epochs"] == 1
    early = tmp_path / "fixed-validation" / "epochs" / "epoch-000001.pt"
    assert torch.load(early, weights_only=False)["epoch"] == 1
    snapshot = tmp_path / "fixed-validation" / "epochs" / "epoch-000002.pt"
    snapshot_bytes = snapshot.read_bytes()
    assert snapshot_bytes == (tmp_path / "fixed-validation" / "latest.pt").read_bytes()
    control = fixed.copy()
    control[control.index(str(tmp_path / "fixed-validation"))] = str(tmp_path / "no-retention")
    subprocess.run(
        control + ["2", "--validation-seed", "17"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    def assert_equal(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                assert_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                assert_equal(a, b)
        else:
            assert left == right

    retained_state = torch.load(snapshot, weights_only=False)
    control_state = torch.load(tmp_path / "no-retention" / "latest.pt", weights_only=False)
    assert_equal(retained_state, control_state)
    # Repair a final snapshot without requiring an extra training epoch.
    snapshot.unlink()
    repaired = subprocess.run(
        fixed + ["2", "--validation-seed", "17", "--retain-every-epochs", "2", "--resume"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert "retained_checkpoint_recovered=" in repaired.stdout
    assert snapshot.read_bytes() == snapshot_bytes
    assert torch.load(tmp_path / "fixed-validation" / "latest.pt", weights_only=False)["epoch"] == 2
    # A conflicting existing file is never overwritten.
    snapshot.write_bytes(b"unrelated checkpoint")
    conflict = subprocess.run(
        fixed + ["3", "--validation-seed", "17", "--retain-every-epochs", "2", "--resume"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert conflict.returncode != 0 and "retained checkpoint differs" in conflict.stderr
    assert snapshot.read_bytes() == b"unrelated checkpoint"
    snapshot.unlink()
    subprocess.run(
        fixed + ["3", "--validation-seed", "17", "--retain-every-epochs", "2", "--resume"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        control + ["3", "--validation-seed", "17", "--retain-every-epochs", "1", "--resume"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    resumed_with_retention = tmp_path / "no-retention" / "epochs" / "epoch-000003.pt"
    assert (
        resumed_with_retention.read_bytes()
        == (tmp_path / "no-retention" / "latest.pt").read_bytes()
    )
    assert_equal(
        torch.load(tmp_path / "fixed-validation" / "latest.pt", weights_only=False),
        torch.load(resumed_with_retention, weights_only=False),
    )
    assert snapshot.read_bytes() == snapshot_bytes
    assert torch.load(tmp_path / "fixed-validation" / "latest.pt", weights_only=False)["epoch"] == 3
    changed_seed = subprocess.run(
        fixed + ["3", "--validation-seed", "18", "--resume"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert changed_seed.returncode != 0 and "identity" in changed_seed.stderr
    (tmp_path / "duplicate.npz").write_bytes((tmp_path / "sample.npz").read_bytes())
    (tmp_path / "duplicate.json").write_text(json.dumps(["duplicate.npz"]))
    leaked = cmd.copy()
    leaked[leaked.index(str(tmp_path / "validation.json"))] = str(tmp_path / "duplicate.json")
    leaked[leaked.index(str(tmp_path / "run"))] = str(tmp_path / "leaked")
    rejected_split = subprocess.run(leaked + ["1"], env=env, capture_output=True, text=True)
    assert rejected_split.returncode != 0
    assert "identical files" in rejected_split.stderr
    assert not (tmp_path / "leaked").exists()
    subprocess.run(cmd + ["2", "--resume"], check=True, env=env, capture_output=True, text=True)
    assert (tmp_path / "run" / "latest.pt").exists()
    assert len(list((tmp_path / "run").glob("session-*.json"))) == 2
    continuous = cmd.copy()
    continuous[continuous.index(str(tmp_path / "run"))] = str(tmp_path / "continuous")
    subprocess.run(continuous + ["2"], check=True, env=env, capture_output=True, text=True)
    resumed_state = torch.load(tmp_path / "run" / "latest.pt", weights_only=False)
    continuous_state = torch.load(tmp_path / "continuous" / "latest.pt", weights_only=False)
    for name, value in resumed_state["model"].items():
        torch.testing.assert_close(value, continuous_state["model"][name], rtol=0, atol=0)
    for name, value in resumed_state["ema"].items():
        torch.testing.assert_close(value, continuous_state["ema"][name], rtol=0, atol=0)
    assert resumed_state["scheduler"] == continuous_state["scheduler"]
    # Three microbatches produce one full group and one partial group per epoch.
    (tmp_path / "accumulation.json").write_text(json.dumps(["sample.npz"] * 3))
    accumulated = cmd.copy()
    accumulated[accumulated.index(str(tmp_path / "list.json"))] = str(
        tmp_path / "accumulation.json"
    )
    accumulated[accumulated.index(str(tmp_path / "run"))] = str(tmp_path / "accumulated")
    accumulated[accumulated.index("--epochs") : accumulated.index("--epochs")] = [
        "--accumulation-steps",
        "2",
        "--fused-adamw",
        "--precision",
        "bf16",
    ]
    bf16_first = subprocess.run(
        accumulated + ["1"], check=True, env=env, capture_output=True, text=True
    )
    assert "loss=nan" not in bf16_first.stdout.lower()
    assert "loss=inf" not in bf16_first.stdout.lower()
    subprocess.run(
        accumulated + ["2", "--resume"], check=True, env=env, capture_output=True, text=True
    )
    uninterrupted = accumulated.copy()
    uninterrupted[uninterrupted.index(str(tmp_path / "accumulated"))] = str(
        tmp_path / "accumulated-full"
    )
    subprocess.run(uninterrupted + ["2"], check=True, env=env, capture_output=True, text=True)
    acc_state = torch.load(tmp_path / "accumulated" / "latest.pt", weights_only=False)
    full_state = torch.load(tmp_path / "accumulated-full" / "latest.pt", weights_only=False)
    for key in ("model", "ema"):
        for name, value in acc_state[key].items():
            torch.testing.assert_close(value, full_state[key][name], rtol=0, atol=0)
    assert acc_state["scheduler"] == full_state["scheduler"]
    assert all(torch.isfinite(value).all() for value in acc_state["model"].values())
    # Step warmup advances once per optimizer update, including a partial group.
    step_run = accumulated.copy()
    step_run[step_run.index(str(tmp_path / "accumulated"))] = str(tmp_path / "step-run")
    step_run[step_run.index("--epochs") : step_run.index("--epochs")] = ["--warmup-steps", "6"]
    subprocess.run(step_run + ["1"], check=True, env=env, capture_output=True, text=True)
    subprocess.run(
        step_run + ["2", "--resume"], check=True, env=env, capture_output=True, text=True
    )
    step_full = step_run.copy()
    step_full[step_full.index(str(tmp_path / "step-run"))] = str(tmp_path / "step-full")
    subprocess.run(step_full + ["2"], check=True, env=env, capture_output=True, text=True)
    step_state = torch.load(tmp_path / "step-run" / "latest.pt", weights_only=False)
    step_full_state = torch.load(tmp_path / "step-full" / "latest.pt", weights_only=False)
    assert step_state["scheduler"]["last_epoch"] == 4
    assert step_state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.00007)
    assert step_state["scheduler"] == step_full_state["scheduler"]
    for key in ("model", "ema"):
        for name, value in step_state[key].items():
            torch.testing.assert_close(value, step_full_state[key][name], rtol=0, atol=0)
    changed_precision = accumulated.copy()
    changed_precision[changed_precision.index("bf16")] = "fp32"
    mismatch = subprocess.run(
        changed_precision + ["3", "--resume"], env=env, capture_output=True, text=True
    )
    assert mismatch.returncode != 0 and "identity" in mismatch.stderr
    persistent = accumulated.copy()
    with np.load(tmp_path / "sample.npz") as sample:
        for index in (1, 2):
            varied = {name: sample[name].copy() for name in sample.files}
            varied["ego_agent_future"] += index * 0.03
            np.savez(tmp_path / f"sample-{index}.npz", **varied)
    (tmp_path / "persistent.json").write_text(
        json.dumps(["sample.npz", "sample-1.npz", "sample-2.npz"])
    )
    persistent[persistent.index(str(tmp_path / "accumulation.json"))] = str(
        tmp_path / "persistent.json"
    )
    persistent[persistent.index(str(tmp_path / "accumulated"))] = str(tmp_path / "persistent")
    persistent[persistent.index("--epochs") : persistent.index("--epochs")] = [
        "--workers",
        "1",
        "--persistent-workers",
    ]
    subprocess.run(persistent + ["1"], check=True, env=env, capture_output=True, text=True)
    subprocess.run(
        persistent + ["2", "--resume"], check=True, env=env, capture_output=True, text=True
    )
    persistent_full = persistent.copy()
    persistent_full[persistent_full.index(str(tmp_path / "persistent"))] = str(
        tmp_path / "persistent-full"
    )
    subprocess.run(persistent_full + ["2"], check=True, env=env, capture_output=True, text=True)
    persistent_state = torch.load(tmp_path / "persistent" / "latest.pt", weights_only=False)
    persistent_full_state = torch.load(
        tmp_path / "persistent-full" / "latest.pt", weights_only=False
    )
    for key in ("model", "ema"):
        for name, value in persistent_state[key].items():
            torch.testing.assert_close(value, persistent_full_state[key][name], rtol=0, atol=0)
    assert persistent_state["scheduler"] == persistent_full_state["scheduler"]
    before = (tmp_path / "run" / "latest.pt").read_bytes()
    rejected = subprocess.run(
        cmd + ["3", "--resume", "--lr", "0.02"], env=env, capture_output=True, text=True
    )
    assert rejected.returncode != 0
    assert "identity" in rejected.stderr
    assert (tmp_path / "run" / "latest.pt").read_bytes() == before
    assert len(list((tmp_path / "run").glob("session-*.json"))) == 2
    evaluation = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.evaluate",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "list.json"),
            "--config",
            str(tmp_path / "config.json"),
            "--checkpoint",
            str(tmp_path / "run" / "latest.pt"),
            "--steps",
            "2",
            "--ema",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert json.loads(evaluation.stdout)["protocol"] == "diagnostic_ego_open_loop"
    assert json.loads(evaluation.stdout)["weights"] == "ema"
    assert json.loads(evaluation.stdout)["temperature"] == 0.5
    guided = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.evaluate",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "list.json"),
            "--config",
            str(tmp_path / "config.json"),
            "--checkpoint",
            str(tmp_path / "run" / "latest.pt"),
            "--steps",
            "4",
            "--ema",
            "--collision-guidance",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert json.loads(guided.stdout)["collision_guidance"] is True
    official = {}
    for key, value in resumed_state["model"].items():
        if key.startswith("encoder."):
            name = key.removeprefix("encoder.")
            for local, upstream in (
                ("agents.", "neighbor_encoder."),
                ("static.", "static_encoder."),
                ("lanes.", "lane_encoder."),
                ("position.", "pos_emb."),
            ):
                if name.startswith(local):
                    name = upstream + name[len(local) :]
                    break
            official["encoder.encoder." + name] = value
        else:
            name = key.removeprefix("decoder.").replace(
                "route_encoder.mixer.", "route_encoder.Mixer."
            )
            official["decoder.decoder.dit." + name] = value
    torch.save({"model": official}, tmp_path / "official.pt")
    imported = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.evaluate",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "list.json"),
            "--config",
            str(tmp_path / "config.json"),
            "--checkpoint",
            str(tmp_path / "official.pt"),
            "--steps",
            "2",
            "--official-checkpoint",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert json.loads(imported.stdout)["official_checkpoint"] is True
    benchmark = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.benchmark",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "list.json"),
            "--config",
            str(tmp_path / "config.json"),
            "--warmup",
            "0",
            "--steps",
            "1",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert set(json.loads(benchmark.stdout)["results"]) == {"loader", "cached_step", "end_to_end"}
    tuning = tmp_path / "tuning.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.tuning",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "list.json"),
            "--config",
            str(tmp_path / "config.json"),
            "--max-seconds",
            "30",
            "--output",
            str(tuning),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    report = json.loads(tuning.read_text())
    assert report["baseline_measured"]
    assert report["trials"][0]["status"] == "measured"


def test_evaluation_cli_requires_explicit_checkpoint():
    import os
    import subprocess
    import sys

    process = subprocess.run(
        [sys.executable, "-m", "diffusion_planner.evaluate", "--help"],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0
    assert "--checkpoint" in process.stdout


def test_progress_eta_uses_current_session_remaining_work():
    from datetime import datetime, timezone

    from diffusion_planner.training import estimate_progress

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    progress = estimate_progress(
        start_epoch=4, completed_epoch=6, total_epochs=10, elapsed_seconds=20, now=now
    )
    assert progress["remaining_seconds"] == 40
    assert progress["finish"].isoformat() == "2026-01-01T00:00:40+00:00"
    assert progress["provisional"] is False


def test_benchmark_requires_real_data_arguments():
    import os
    import subprocess
    import sys

    process = subprocess.run(
        [sys.executable, "-m", "diffusion_planner.benchmark", "--help"],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0
    assert "--manifest" in process.stdout


def test_checkpoint_restores_scheduler_and_ema(tmp_path):
    from diffusion_planner.training import ExponentialMovingAverage

    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    ema = ExponentialMovingAverage(model, decay=0.5)
    with torch.no_grad():
        model.weight.fill_(2.0)
    ema.update(model)
    expected = ema.state_dict()["weight"].clone()
    optimizer.step()
    scheduler.step()
    save_checkpoint(
        tmp_path / "state.pt", model, optimizer, epoch=1, identity="a", scheduler=scheduler, ema=ema
    )
    with torch.no_grad():
        ema.shadow["weight"].zero_()
    optimizer.param_groups[0]["lr"] = 5.0
    load_checkpoint(
        tmp_path / "state.pt", model, optimizer, identity="a", scheduler=scheduler, ema=ema
    )
    assert optimizer.param_groups[0]["lr"] == 0.5
    assert scheduler.last_epoch == 1
    torch.testing.assert_close(ema.shadow["weight"], expected)


def test_training_cli_supports_augmentation(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from dataclasses import asdict

    import numpy as np
    from test_model import config

    cfg = config()
    cfg.future_len = 21
    ego = np.zeros((21, 3), dtype="float32")
    ego[:, 0] = np.arange(1, 22) * 0.5
    np.savez(
        tmp_path / "sample.npz",
        ego_current_state=np.array([0, 0, 1, 0, 5, 0, 0, 0, 0, 0], dtype="float32"),
        ego_agent_future=ego,
        neighbor_agents_past=np.ones((3, 4, 11), dtype="float32"),
        neighbor_agents_future=np.ones((2, 21, 3), dtype="float32"),
        static_objects=np.ones((2, 10), dtype="float32"),
        lanes=np.ones((3, 4, 12), dtype="float32"),
        lanes_speed_limit=np.ones((3, 1), dtype="float32"),
        lanes_has_speed_limit=np.ones((3, 1), dtype="bool"),
        route_lanes=np.ones((2, 4, 12), dtype="float32"),
    )
    (tmp_path / "list.json").write_text(json.dumps(["sample.npz"]))
    (tmp_path / "config.json").write_text(json.dumps(asdict(cfg)))
    command = [
        sys.executable,
        "-m",
        "diffusion_planner.train",
        "--data-dir",
        str(tmp_path),
        "--manifest",
        str(tmp_path / "list.json"),
        "--config",
        str(tmp_path / "config.json"),
        "--output",
        str(tmp_path / "run"),
        "--epochs",
        "1",
        "--augment",
    ]
    subprocess.run(
        command,
        check=True,
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "run" / "latest.pt").exists()
    resumed = command.copy()
    resumed[resumed.index("--epochs") + 1] = "2"
    subprocess.run(
        resumed + ["--resume"],
        check=True,
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        capture_output=True,
        text=True,
    )
    continuous = resumed.copy()
    continuous[continuous.index(str(tmp_path / "run"))] = str(tmp_path / "continuous")
    subprocess.run(
        continuous,
        check=True,
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        capture_output=True,
        text=True,
    )
    left = torch.load(tmp_path / "run" / "latest.pt", weights_only=False)
    right = torch.load(tmp_path / "continuous" / "latest.pt", weights_only=False)
    for group in ("model", "ema"):
        for name, value in left[group].items():
            torch.testing.assert_close(value, right[group][name], rtol=0, atol=0)


def test_planner_learns_one_fixed_synthetic_batch():
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner
    from diffusion_planner.training import train_step

    torch.manual_seed(31)
    cfg = config()
    cfg.encoder_drop_path_rate = 0
    cfg.decoder_drop_path_rate = 0
    model = DiffusionPlanner(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = inputs(cfg, batch=1)
    ego = torch.randn(1, cfg.future_len, 4)
    neighbors = torch.randn(1, cfg.predicted_neighbor_num, cfg.future_len, 4)
    mask = torch.zeros(1, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool)
    history = []
    for _ in range(12):
        torch.manual_seed(99)  # Hold diffusion time/noise fixed for this learning probe.
        history.append(train_step(model, optimizer, batch, ego, neighbors, mask)["loss"].item())
    assert history[-1] < history[0] * 0.8


def test_validation_is_deterministic_and_preserves_training_rng():
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner
    from diffusion_planner.training import validate

    cfg = config()
    model = DiffusionPlanner(cfg)
    batch = (
        inputs(cfg, batch=1),
        torch.randn(1, cfg.future_len, 4),
        torch.randn(1, cfg.predicted_neighbor_num, cfg.future_len, 4),
        torch.zeros(1, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool),
    )
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    first = validate(model, [batch], device=torch.device("cpu"), seed=9)
    torch.testing.assert_close(torch.rand(3), expected)
    second = validate(model, [batch], device=torch.device("cpu"), seed=9)
    assert first == second
    assert model.training


def test_dataset_identity_exposes_content_hashes_for_split_leakage(tmp_path):
    import json

    from diffusion_planner.training import dataset_identity

    (tmp_path / "a.npz").write_bytes(b"same sample")
    (tmp_path / "b.npz").write_bytes(b"same sample")
    train = tmp_path / "train.json"
    val = tmp_path / "val.json"
    train.write_text(json.dumps(["a.npz"]))
    val.write_text(json.dumps(["b.npz"]))
    train_hashes, val_hashes = set(), set()
    dataset_identity(tmp_path, train, {}, files_out=train_hashes)
    dataset_identity(tmp_path, val, {}, files_out=val_hashes)
    assert train_hashes & val_hashes


def test_epoch_losses_weight_neighbor_terms_by_valid_points():
    from diffusion_planner.training import LossAccumulator

    metrics = LossAccumulator()
    metrics.add(
        {
            "ego_planning_loss": torch.tensor(2.0),
            "neighbor_prediction_loss": torch.tensor(0.0),
            "gradient_norm": torch.tensor(1.0),
        },
        batch_size=3,
        valid_neighbors=1,
    )
    metrics.add(
        {
            "ego_planning_loss": torch.tensor(4.0),
            "neighbor_prediction_loss": torch.tensor(10.0),
            "gradient_norm": torch.tensor(3.0),
        },
        batch_size=1,
        valid_neighbors=9,
    )
    result = metrics.summary(planning_weight=2.0)
    assert result["ego_planning_loss"] == 2.5
    assert result["neighbor_prediction_loss"] == 9
    assert result["loss"] == 14
    assert result["gradient_norm"] == 1.5


@pytest.mark.parametrize(("valid_counts", "neighbor_loss"), [((1, 3), 4.0), ((0, 0), 0.0)])
def test_validation_weights_loss_by_valid_neighbor_points(valid_counts, neighbor_loss):
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner
    from diffusion_planner.training import validate

    cfg = config()
    model = DiffusionPlanner(cfg)
    batches = []
    # The initial prediction is zero. The two poses have normalized squared errors 1 and 5.
    for batch_size, x, valid in zip((2, 1), (10.0, 50.0), valid_counts, strict=True):
        pose = torch.tensor([x, 0.0, 1.0, 0.0])
        ego = pose.expand(batch_size, cfg.future_len, 4)
        neighbors = pose.expand(batch_size, cfg.predicted_neighbor_num, cfg.future_len, 4)
        mask = torch.ones(neighbors.shape[:-1], dtype=torch.bool)
        mask.view(-1)[:valid] = False
        batches.append((inputs(cfg, batch=batch_size), ego, neighbors, mask))

    result = validate(model, batches, device=torch.device("cpu"), seed=9, planning_weight=3.0)
    assert result == pytest.approx(
        {
            "ego_planning_loss": 7.0 / 3.0,
            "neighbor_prediction_loss": neighbor_loss,
            "loss": 7.0 + neighbor_loss,
        }
    )


def test_progress_reports_total_and_timestamp_for_resumed_session():
    from datetime import datetime, timezone

    from diffusion_planner.training import estimate_progress

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    progress = estimate_progress(
        start_epoch=3, completed_epoch=5, total_epochs=10, elapsed_seconds=20, now=now
    )
    assert progress["completed_epochs"] == 5
    assert progress["total_epochs"] == 10
    assert progress["fraction_complete"] == 0.5
    assert progress["updated_at"] == now
    assert progress["remaining_seconds"] == 50
    assert progress["finish"].utcoffset().total_seconds() == 0
    assert not progress["provisional"]


def test_diagnostic_svg_ignores_padding_and_rejects_nonfinite():
    from diffusion_planner.training import trajectory_svg

    predicted = torch.tensor([[0.0, 0.0], [1.0, 2.0], [float("nan"), 0.0]])
    target = torch.tensor([[0.0, 0.0], [2.0, 3.0], [float("nan"), 0.0]])
    svg = trajectory_svg(predicted, target, torch.tensor([True, True, False]))
    assert "diagnostic" in svg and "meters" in svg
    assert "nan" not in svg.lower()
    with pytest.raises(ValueError, match="finite"):
        trajectory_svg(predicted, target, torch.tensor([True, True, True]))
    with pytest.raises(ValueError, match="valid"):
        trajectory_svg(predicted, target, torch.tensor([False, False, False]))


def test_trajectory_diagnostic_does_not_advance_random_state():
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner
    from diffusion_planner.training import diagnostic_trajectory

    torch.set_num_threads(1)
    cfg = config()
    model = DiffusionPlanner(cfg).train()
    batch = inputs(cfg, batch=1)
    ego = torch.zeros(1, cfg.future_len, 4)
    neighbors = torch.zeros(1, cfg.predicted_neighbor_num, cfg.future_len, 4)
    mask = torch.ones(1, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool)
    mask[:, 0, :2] = False
    before = torch.get_rng_state().clone()
    svg = diagnostic_trajectory(
        model, [(batch, ego, neighbors, mask)], device=torch.device("cpu"), seed=7
    )
    assert torch.equal(before, torch.get_rng_state())
    assert model.training
    assert "neighbor" in svg
    assert svg == diagnostic_trajectory(
        model, [(batch, ego, neighbors, mask)], device=torch.device("cpu"), seed=7
    )


def test_trajectory_logging_requires_mlflow():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.train",
            "--data-dir",
            "missing",
            "--manifest",
            "missing",
            "--output",
            "missing",
            "--epochs",
            "1",
            "--log-trajectory",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "--log-trajectory requires --mlflow-uri" in result.stderr


def test_accumulation_weights_samples_and_valid_neighbor_points():
    from diffusion_planner.training import accumulated_train_step

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(1.0))

        def diffusion_loss(self, inputs, ego, neighbor, mask):
            ego_loss = ((self.value - ego) ** 2).mean()
            valid = ~mask
            neighbor_loss = (
                ((self.value - neighbor[valid]) ** 2).mean() if valid.any() else self.value * 0
            )
            return {"ego_planning_loss": ego_loss, "neighbor_prediction_loss": neighbor_loss}

    def batch(ego, neighbors, mask):
        return ({}, torch.tensor(ego), torch.tensor(neighbors), torch.tensor(mask))

    microbatches = [
        batch([0.0, 2.0], [[0.0, 9.0], [9.0, 9.0]], [[False, True], [True, True]]),
        batch([4.0], [[2.0, 4.0]], [[False, False]]),
    ]
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    losses = accumulated_train_step(model, optimizer, microbatches, max_grad_norm=100)
    # Ego derivative: -2; neighbor derivative: -2. Total derivative -4.
    assert model.value.item() == pytest.approx(1.4)
    assert len(losses) == 2
    assert all(torch.isfinite(loss["gradient_norm"]) for loss in losses)


def test_accumulation_handles_no_valid_neighbors():
    from diffusion_planner.training import accumulated_train_step

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(1.0))

        def diffusion_loss(self, inputs, ego, neighbor, mask):
            return {
                "ego_planning_loss": (self.value - ego).square().mean(),
                "neighbor_prediction_loss": self.value.new_zeros(()),
            }

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = ({}, torch.tensor([0.0]), torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool))
    accumulated_train_step(model, optimizer, [batch], max_grad_norm=100)
    assert model.value.item() == pytest.approx(0.8)


def test_compile_option_preserves_model_checkpoint_keys(monkeypatch):
    from diffusion_planner.train import configure_compilation

    model = torch.nn.Linear(2, 1)
    called = []
    monkeypatch.setattr(model, "compile", lambda: called.append(True))
    keys = list(model.state_dict())
    configure_compilation(model, enabled=False)
    assert not called
    configure_compilation(model, enabled=True)
    assert called == [True]
    assert list(model.state_dict()) == keys
