"""Bounded CPU loader and thread tuning against a checked FP32 baseline."""

import argparse
import io
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.data import NuPlanDataset, normalize_observations
from diffusion_planner.training import accumulated_train_step, train_step


def equivalent(reference: dict, candidate: dict, *, rtol=1e-4, atol=1e-6) -> bool:
    """Check outputs, losses, gradients and parameters after short learning."""
    for key in ("output", "losses"):
        if not torch.isfinite(candidate[key]).all() or not torch.allclose(
            reference[key], candidate[key], rtol=rtol, atol=atol
        ):
            return False
    for key in ("gradients", "parameters"):
        if reference[key].keys() != candidate[key].keys():
            return False
        for name, value in reference[key].items():
            other = candidate[key][name]
            if not torch.isfinite(other).all() or not torch.allclose(
                value, other, rtol=rtol, atol=atol
            ):
                return False
    return True


def hardware_inventory():
    """Report resources available to the current process; unknown limits stay None."""
    affinity = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    try:
        memory = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        memory = None
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        quota_cpus = None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        quota_cpus = None
    try:
        limit_text = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        current = int(Path("/sys/fs/cgroup/memory.current").read_text())
        limit = None if limit_text == "max" else int(limit_text)
        headroom = max(0, limit - current) if limit is not None else None
    except (OSError, ValueError):
        limit, current, headroom = None, None, None
    return {
        "cpu_affinity_count": affinity,
        "cgroup_memory_limit_bytes": limit,
        "cgroup_memory_current_bytes": current,
        "cgroup_memory_headroom_bytes": headroom,
        "cpu_quota_cores": quota_cpus,
        "available_memory_bytes": memory,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": torch.cuda.device_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }


def select_candidate(trials):
    """Choose a repeatable, equivalent candidate that beats the baseline by 5%."""
    baseline = [t for t in trials if t["candidate"] == "baseline"]
    if len(baseline) < 2 or any(
        t["status"] != "measured" or not t.get("correct") for t in baseline
    ):
        return "baseline"
    baseline_mean = sum(t["seconds"] for t in baseline) / len(baseline)
    selected, best = "baseline", baseline_mean
    for name in dict.fromkeys(t["candidate"] for t in trials if t["candidate"] != "baseline"):
        results = [t for t in trials if t["candidate"] == name]
        if len(results) < 2 or any(
            t["status"] != "measured" or not t.get("correct") for t in results
        ):
            continue
        elapsed = sum(t["seconds"] for t in results) / len(results)
        if elapsed < baseline_mean * 0.95 and elapsed < best:
            selected, best = name, elapsed
    return selected


def candidate(
    data_dir,
    manifest,
    config,
    batch_size,
    threads,
    steps,
    result,
    workers=0,
    fused=False,
    microbatch=None,
    compile_model=False,
    precision="fp32",
    persistent=False,
    prefetch_factor=2,
):
    """Run one isolated candidate using actual loss, gradients and updates."""
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    cfg = PlannerConfig(**config)
    dataset = NuPlanDataset(
        data_dir,
        manifest,
        past_neighbors=cfg.agent_num,
        predicted_neighbors=cfg.predicted_neighbor_num,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=persistent,
        prefetch_factor=prefetch_factor if workers else None,
        generator=torch.Generator().manual_seed(42),
    )

    def batches():
        while True:
            yield from loader

    stream = batches()
    batch = next(stream)
    microbatch = batch_size if microbatch is None else microbatch
    if microbatch < 1 or microbatch > batch_size:
        raise ValueError("microbatch must be between one and effective batch size")

    def split(batch):
        raw_inputs, ego, neighbors, mask = batch
        batches = []
        for begin in range(0, ego.size(0), microbatch):
            part = slice(begin, begin + microbatch)
            inputs = normalize_observations(
                {name: value[part] for name, value in raw_inputs.items()}
            )
            batches.append((inputs, ego[part], neighbors[part], mask[part]))
        return batches

    model = DiffusionPlanner(cfg)
    if compile_model:
        model.compile()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=fused)
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        outputs = []
        for inputs, ego, _, _ in split(batch):
            encoded, _ = model(inputs)
            noisy = torch.randn(ego.size(0), cfg.participant_num, cfg.trajectory_dim)
            outputs.append(model.denoise(noisy, torch.full((ego.size(0),), 0.5), encoded, inputs))
        output = torch.cat(outputs)
    torch.manual_seed(314)

    def update(model, optimizer, group):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
            return update_autocast(model, optimizer, group)

    def update_autocast(model, optimizer, group):
        if len(group) == 1:
            return train_step(model, optimizer, *group[0])["loss"]
        results = accumulated_train_step(model, optimizer, group)
        samples = sum(ego.size(0) for _, ego, _, _ in group)
        valid = sum(int((~mask).sum()) for _, _, _, mask in group)
        ego_loss = sum(
            loss["ego_planning_loss"] * (ego.size(0) / samples)
            for (_, ego, _, _), loss in zip(group, results, strict=True)
        )
        neighbor_loss = sum(
            loss["neighbor_prediction_loss"] * (int((~mask).sum()) / max(valid, 1))
            for (_, _, _, mask), loss in zip(group, results, strict=True)
        )
        return ego_loss + neighbor_loss

    losses = []
    update(model, optimizer, split(batch))
    start = time.perf_counter()
    samples = 0
    for _ in range(steps):
        batch = next(stream)
        group = split(batch)
        losses.append(update(model, optimizer, group).item())
        samples += batch[1].size(0)
    elapsed = time.perf_counter() - start
    # Verify model/optimizer portability before any candidate can be selected.
    checkpoint = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
    checkpoint.seek(0)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    clone = DiffusionPlanner(cfg)
    clone.load_state_dict(restored["model"])
    clone_optimizer = torch.optim.AdamW(clone.parameters(), lr=1e-4, fused=fused)
    clone_optimizer.load_state_dict(restored["optimizer"])
    rng = torch.get_rng_state()
    update(model, optimizer, group)
    torch.set_rng_state(rng)
    update(clone, clone_optimizer, group)
    portable = all(
        torch.equal(value, clone.state_dict()[name]) for name, value in model.state_dict().items()
    )
    torch.save(
        {
            "output": output.detach().float(),
            "losses": torch.tensor(losses),
            "gradients": {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            },
            "parameters": {
                name: value.detach().clone() for name, value in model.state_dict().items()
            },
            "checkpoint_portable": portable,
            "seconds": elapsed,
            "samples": samples,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        result,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-trials", type=int, default=6)
    parser.add_argument(
        "--include-workers", action="store_true", help="also compare a one-worker loader"
    )
    parser.add_argument(
        "--include-fused", action="store_true", help="compare fused AdamW in isolated FP32 trials"
    )
    parser.add_argument(
        "--include-microbatch",
        action="store_true",
        help="compare smaller microbatches at the same effective batch",
    )
    parser.add_argument("--child-microbatch", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--include-compile", action="store_true", help="compare compiled model calls when supported"
    )
    parser.add_argument("--include-bf16", action="store_true", help="compare CPU bfloat16")
    parser.add_argument("--child-bf16", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child-compile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child-fused", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--child-result", help=argparse.SUPPRESS)
    parser.add_argument("--child-workers", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--child-persistent", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child-prefetch", type=int, default=2, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.steps < 2 or args.max_seconds <= 0 or args.max_trials < 1:
        parser.error("positive batch/time and at least two steps are required")
    cfg = asdict(
        PlannerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    )
    if args.child_threads is not None:
        if args.child_result is None:
            parser.error("child result path is required")
        candidate(
            args.data_dir,
            args.manifest,
            cfg,
            args.batch_size,
            args.child_threads,
            args.steps,
            args.child_result,
            workers=args.child_workers,
            fused=args.child_fused,
            microbatch=args.child_microbatch,
            compile_model=args.child_compile,
            precision="bf16" if args.child_bf16 else "fp32",
            persistent=args.child_persistent,
            prefetch_factor=args.child_prefetch,
        )
        return
    hardware = hardware_inventory()
    cpus = hardware["cpu_affinity_count"]
    settings = [("baseline", 1, 0), ("baseline", 1, 0)]
    if cpus >= 2:
        settings += [("two_threads", 2, 0), ("two_threads", 2, 0)]
    if args.include_workers:
        settings += [
            ("one_worker", 1, 1),
            ("one_worker", 1, 1),
            ("persistent_worker", 1, 1),
            ("persistent_worker", 1, 1),
            ("prefetch_four", 1, 1),
            ("prefetch_four", 1, 1),
        ]
    if args.include_fused:
        settings += [("fused_adamw", 1, 0), ("fused_adamw", 1, 0)]
    if args.include_microbatch and args.batch_size >= 2 and args.batch_size % 2 == 0:
        settings += [("half_microbatch", 1, 0), ("half_microbatch", 1, 0)]
    if args.include_compile:
        settings += [("compiled", 1, 0), ("compiled", 1, 0)]
    if args.include_bf16:
        settings += [("bf16", 1, 0), ("bf16", 1, 0)]
    omitted = sorted({name for name, _, _ in settings[args.max_trials :]})
    settings = settings[: args.max_trials]
    trials, reference = [], None
    deadline = time.monotonic() + args.max_seconds
    identity = None
    identity_status = "time_limit"
    try:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import json,sys; from diffusion_planner.training import dataset_identity; "
                    "print(dataset_identity(sys.argv[1],sys.argv[2],json.loads(sys.argv[3])))",
                    args.data_dir,
                    args.manifest,
                    json.dumps({"model": cfg}),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=remaining,
            )
            identity = probe.stdout.strip()
            identity_status = "measured"
    except subprocess.TimeoutExpired:
        pass
    except (subprocess.CalledProcessError, OSError) as exc:
        identity_status = f"failed: {exc}"
    with tempfile.TemporaryDirectory(prefix="planner-tune-") as directory:
        for index, (name, threads, workers) in enumerate(settings):
            remaining = deadline - time.monotonic()
            entry = {"candidate": name, "threads": threads, "workers": workers}
            if remaining <= 0:
                entry["status"] = "time_limit"
                trials.append(entry)
                continue
            result = str(Path(directory) / f"{index}.pt")
            command = [
                sys.executable,
                "-m",
                "diffusion_planner.tuning",
                "--data-dir",
                args.data_dir,
                "--manifest",
                args.manifest,
                "--batch-size",
                str(args.batch_size),
                "--steps",
                str(args.steps),
                "--max-seconds",
                str(args.max_seconds),
                "--output",
                args.output,
                "--child-threads",
                str(threads),
                "--child-result",
                result,
                "--child-workers",
                str(workers),
            ]
            if args.config:
                command += ["--config", args.config]
            if name == "fused_adamw":
                command.append("--child-fused")
            if name == "half_microbatch":
                command += ["--child-microbatch", str(args.batch_size // 2)]
            if name == "compiled":
                command.append("--child-compile")
            if name == "bf16":
                command.append("--child-bf16")
            if name in {"persistent_worker", "prefetch_four"}:
                command.append("--child-persistent")
            if name == "prefetch_four":
                command += ["--child-prefetch", "4"]
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    stdout, stderr = process.communicate(timeout=remaining)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
                    raise
                if process.returncode:
                    raise subprocess.CalledProcessError(
                        process.returncode, command, output=stdout, stderr=stderr[-1000:]
                    )
                data = torch.load(result, map_location="cpu", weights_only=True)
                entry.update(
                    status="measured",
                    seconds=data["seconds"],
                    samples=data["samples"],
                    peak_rss_kib=data["peak_rss_kib"],
                    checkpoint_portable=data["checkpoint_portable"],
                )
                if name == "baseline" and reference is None:
                    reference = data
                    entry["correct"] = data["checkpoint_portable"]
                elif reference is None:
                    entry["correct"] = False
                    entry["reason"] = "baseline was not measured"
                else:
                    entry["correct"] = equivalent(reference, data) and data["checkpoint_portable"]

            except subprocess.TimeoutExpired:
                entry["status"] = "time_limit"
            except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
                entry.update(
                    status="failed",
                    error=(getattr(exc, "stderr", None) or str(exc))[-1000:],
                )
            trials.append(entry)
    selected_name = select_candidate(trials)
    selected = next((entry for entry in trials if entry["candidate"] == selected_name), None)
    report = {
        "selected_candidate": selected_name,
        "selected_threads": selected["threads"] if selected else 1,
        "selected_workers": selected["workers"] if selected else 0,
        "selected_persistent_workers": selected_name in {"persistent_worker", "prefetch_four"},
        "selected_prefetch_factor": 4 if selected_name == "prefetch_four" else 2,
        "selected_fused": selected_name == "fused_adamw",
        "selected_compile": selected_name == "compiled",
        "selected_precision": "bf16" if selected_name == "bf16" else "fp32",
        "selected_accumulation_steps": 2 if selected_name == "half_microbatch" else 1,
        "selected_microbatch": (
            args.batch_size // 2 if selected_name == "half_microbatch" else args.batch_size
        ),
        "selection": (
            "baseline retained without two valid baseline trials"
            if sum(t["candidate"] == "baseline" and t.get("correct", False) for t in trials) < 2
            else "best measured among tested candidates; baseline retained unless two "
            "correct trials are at least 5% faster"
        ),
        "baseline_measured": reference is not None,
        "trials": trials,
        "device": "cpu",
        "precision": "float32",
        "model": cfg,
        "data_identity": identity,
        "data_identity_status": identity_status,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "cpu_affinity_count": cpus,
        "hardware": hardware,
        "max_seconds": args.max_seconds,
        "max_trials": args.max_trials,
        "omitted_candidates": omitted,
        "timing_scope": "end-to-end data loading, normalization, forward, backward and optimizer",
        "limitations": "CPU only; no GPU tuning",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
