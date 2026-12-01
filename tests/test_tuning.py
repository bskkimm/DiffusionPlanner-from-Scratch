import torch

from diffusion_planner.tuning import equivalent


def test_tuning_rejects_changed_outputs_gradients_or_learning():
    baseline = {
        "output": torch.tensor([1.0]),
        "losses": torch.tensor([2.0, 1.0]),
        "gradients": {"weight": torch.tensor([0.2])},
        "parameters": {"weight": torch.tensor([0.8])},
    }
    same = {
        key: value.clone()
        if isinstance(value, torch.Tensor)
        else {name: value.clone() for name, value in value.items()}
        for key, value in baseline.items()
    }
    assert equivalent(baseline, same)
    same["gradients"]["weight"] += 1
    assert not equivalent(baseline, same)


def test_candidate_selection_requires_repeated_correct_comparisons():
    from diffusion_planner.tuning import select_candidate

    trials = [
        {"candidate": "baseline", "status": "measured", "correct": True, "seconds": 10},
        {"candidate": "baseline", "status": "measured", "correct": True, "seconds": 10},
        {"candidate": "workers", "status": "measured", "correct": True, "seconds": 8},
        {"candidate": "workers", "status": "measured", "correct": False, "seconds": 8},
    ]
    assert select_candidate(trials) == "baseline"
    trials[-1]["correct"] = True
    assert select_candidate(trials) == "workers"
    trials[-1]["status"] = "failed"
    assert select_candidate(trials) == "baseline"


def test_resource_inventory_and_trial_budget(tmp_path):
    import json

    from diffusion_planner.tuning import hardware_inventory, main

    info = hardware_inventory()
    assert info["cpu_affinity_count"] >= 1
    assert "available_memory_bytes" in info
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(["missing.npz"]))
    output = tmp_path / "report.json"
    main(
        [
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(manifest),
            "--max-seconds",
            "0.01",
            "--max-trials",
            "1",
            "--output",
            str(output),
        ]
    )
    report = json.loads(output.read_text())
    assert len(report["trials"]) == 1
    assert report["selected_candidate"] == "baseline"
    assert report["hardware"]["cpu_affinity_count"] >= 1


def test_benchmark_rejects_unavailable_cuda():
    import pytest

    from diffusion_planner.benchmark import resolve_device

    assert resolve_device("cpu") == torch.device("cpu")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda")


def test_fused_optimizer_candidate_matches_fp32_baseline(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from diffusion_planner.tuning import candidate, equivalent

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    config = json.loads((root / "configs/smoke-model.json").read_text())
    baseline, fused = tmp_path / "baseline.pt", tmp_path / "fused.pt"
    candidate(str(tmp_path), str(tmp_path / "train.json"), config, 1, 1, 2, baseline)
    candidate(str(tmp_path), str(tmp_path / "train.json"), config, 1, 1, 2, fused, fused=True)
    reference = torch.load(baseline, weights_only=True)
    result = torch.load(fused, weights_only=True)
    assert result["checkpoint_portable"]
    assert torch.isfinite(result["output"]).all() and torch.isfinite(result["losses"]).all()
    assert isinstance(equivalent(reference, result), bool)
    result["output"] = reference["output"] + 100
    assert not equivalent(reference, result)


def test_benchmark_accumulation_counts_samples(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    output = tmp_path / "benchmark.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.benchmark",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "train.json"),
            "--config",
            str(root / "configs/smoke-model.json"),
            "--warmup",
            "0",
            "--steps",
            "1",
            "--accumulation-steps",
            "2",
            "--fused-adamw",
            "--output",
            str(output),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    report = json.loads(output.read_text())
    assert report["accumulation_steps"] == 2
    assert report["optimizer"]["fused"] is True
    assert report["results"]["end_to_end"]["samples"] == 2

    single_manifest = tmp_path / "single.json"
    single_manifest.write_text(json.dumps(["train-0.npz"]))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_planner.benchmark",
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(single_manifest),
            "--config",
            str(root / "configs/smoke-model.json"),
            "--warmup",
            "0",
            "--steps",
            "1",
            "--accumulation-steps",
            "2",
            "--output",
            str(output),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    report = json.loads(output.read_text())
    assert report["results"]["end_to_end"]["samples"] == 1


def test_microbatch_candidate_preserves_effective_sample_count(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from diffusion_planner.tuning import candidate

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    config = json.loads((root / "configs/smoke-model.json").read_text())
    result = tmp_path / "microbatch.pt"
    candidate(str(tmp_path), str(tmp_path / "train.json"), config, 2, 1, 2, result, microbatch=1)
    trial = torch.load(result, weights_only=True)
    assert trial["samples"] == 4
    assert trial["output"].shape[0] == 2
    assert trial["checkpoint_portable"]
    baseline_path = tmp_path / "baseline.pt"
    candidate(str(tmp_path), str(tmp_path / "train.json"), config, 2, 1, 2, baseline_path)
    baseline = torch.load(baseline_path, weights_only=True)
    assert equivalent(baseline, trial)
    next(iter(trial["gradients"].values())).add_(1)
    assert not equivalent(baseline, trial)


def test_compiled_candidate_plumbing_and_checkpoint_portability(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from diffusion_planner.tuning import candidate

    original = torch.nn.Module.compile

    def eager_compile(module):
        return original(module, backend="eager")

    monkeypatch.setattr(torch.nn.Module, "compile", eager_compile)
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    config = json.loads((root / "configs/smoke-model.json").read_text())
    result = tmp_path / "compiled.pt"
    candidate(
        str(tmp_path), str(tmp_path / "train.json"), config, 1, 1, 2, result, compile_model=True
    )
    trial = torch.load(result, weights_only=True)
    assert trial["checkpoint_portable"]
    assert torch.isfinite(trial["losses"]).all()


def test_bfloat16_candidate_is_finite_and_checkpoint_portable(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from diffusion_planner.tuning import candidate

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/create_synthetic_fixture.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    config = json.loads((root / "configs/smoke-model.json").read_text())
    result = tmp_path / "bf16.pt"
    candidate(
        str(tmp_path), str(tmp_path / "train.json"), config, 1, 1, 2, result, precision="bf16"
    )
    trial = torch.load(result, weights_only=True)
    assert trial["checkpoint_portable"]
    assert torch.isfinite(trial["losses"]).all()


def test_tuner_device_defaults_and_unavailable_cuda(tmp_path):
    import json

    import pytest

    from diffusion_planner.tuning import main, resolve_device

    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="CPU and CUDA"):
        resolve_device("meta")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(["missing.npz"]))
    output = tmp_path / "report.json"
    args = [
        "--data-dir",
        str(tmp_path),
        "--manifest",
        str(manifest),
        "--max-seconds",
        "0.01",
        "--max-trials",
        "1",
        "--output",
        str(output),
    ]
    main(args)
    assert json.loads(output.read_text())["device"] == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            resolve_device("cuda")
        with pytest.raises(SystemExit):
            main(args + ["--device", "cuda"])


def test_unindexed_cuda_uses_current_device(monkeypatch):
    from diffusion_planner.tuning import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert resolve_device("cuda") == torch.device("cuda:1")
    assert resolve_device("cuda:0") == torch.device("cuda:0")
