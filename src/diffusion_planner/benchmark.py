"""Measure practical data and training paths; no automatic tuning."""

import argparse
import json
import os
import platform
import resource
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.data import NuPlanDataset, normalize_observations
from diffusion_planner.training import accumulated_train_step, dataset_identity, train_step


def resolve_device(name):
    """Validate requested benchmark device before allocating model or data."""
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("benchmark supports CPU and CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    return device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--fused-adamw", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", help="optional JSON report path")
    args = parser.parse_args(argv)
    if (
        args.batch_size < 1
        or args.warmup < 0
        or args.steps < 1
        or args.workers < 0
        or args.accumulation_steps < 1
        or args.prefetch_factor < 1
        or (args.persistent_workers and not args.workers)
    ):
        parser.error("invalid batch size, warmup, or steps")
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    torch.manual_seed(42)
    config = PlannerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    dataset = NuPlanDataset(
        args.data_dir,
        args.manifest,
        past_neighbors=config.agent_num,
        predicted_neighbors=config.predicted_neighbor_num,
    )
    identity = dataset_identity(args.data_dir, args.manifest, {"model": asdict(config)})
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor if args.workers else None,
    )
    model = DiffusionPlanner(config).to(device)
    if args.compile_model:
        model.compile()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=args.fused_adamw)
    startup = time.perf_counter() - start

    def batches():
        while True:
            yield from loader

    def update(group):
        prepared = []
        for inputs, ego, neighbors, mask in group:
            # The practical accumulation path prepares CPU microbatches individually.
            prepared.append((normalize_observations(inputs), ego, neighbors, mask))
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"
        ):
            if args.accumulation_steps == 1:
                inputs, ego, neighbors, mask = prepared[0]
                inputs = {name: value.to(device) for name, value in inputs.items()}
                train_step(
                    model, optimizer, inputs, ego.to(device), neighbors.to(device), mask.to(device)
                )
            else:
                accumulated_train_step(model, optimizer, prepared)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Fresh iterator avoids itertools.cycle caching batches and hiding disk reads.
    stream = batches()
    first_batch_start = time.perf_counter()
    cached = next(stream)
    first_batch_seconds = time.perf_counter() - first_batch_start
    warmup_start = time.perf_counter()
    for _ in range(args.warmup):
        update([cached] * args.accumulation_steps)
    warmup_seconds = time.perf_counter() - warmup_start
    results = {}
    for mode in ("loader", "cached_step", "end_to_end"):
        elapsed, wait, samples = 0.0, 0.0, 0
        for _ in range(args.steps):
            before = time.perf_counter()
            group = [
                cached if mode == "cached_step" else next(stream)
                for _ in range(args.accumulation_steps)
            ]
            after_load = time.perf_counter()
            if mode != "loader":
                update(group)
            end = time.perf_counter()
            wait += after_load - before
            elapsed += end - before
            samples += sum(batch[1].shape[0] for batch in group)
        results[mode] = {
            "seconds": elapsed,
            "loader_wait_seconds": wait,
            "samples": samples,
            "samples_per_second": samples / elapsed,
        }
    report = {
        "device": str(device),
        "accelerator_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or "not reported",
        "cpu_affinity_count": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "data_identity": identity,
        "seed": 42,
        "timing_scope": "loader only; cached and end-to-end include loss, "
        "backward, clipping and AdamW update",
        "torch": torch.__version__,
        "model": asdict(config),
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": args.batch_size * args.accumulation_steps,
        "workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": args.prefetch_factor if args.workers else None,
        "warmup_steps": args.warmup,
        "timed_steps": args.steps,
        "data_dir": str(Path(args.data_dir).resolve()),
        "cache": "OS cache not controlled; in-memory batch for cached_step",
        "precision": args.precision,
        "compiled": args.compile_model,
        "optimizer": {"name": "AdamW", "learning_rate": 1e-4, "fused": args.fused_adamw},
        "step_seconds_mean": {
            name: result["seconds"] / args.steps for name, result in results.items()
        },
        "startup_seconds": startup,
        "first_batch_seconds": first_batch_seconds,
        "warmup_seconds": warmup_seconds,
        "results": results,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
