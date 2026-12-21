"""Time bounded shuffled training steps including optional augmentation and EMA.

This does not verify the full dataset; use a separately verified manifest. It
reports measured scope and must not be interpreted as a convergence guarantee.
"""

import argparse
import json
import platform
import resource
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.augmentation import perturb_and_reframe
from diffusion_planner.data import NuPlanDataset, encode_future, normalize_observations
from diffusion_planner.training import ExponentialMovingAverage, train_step


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args(argv)
    if (
        args.batch_size < 1
        or args.workers < 0
        or args.warmup < 0
        or args.steps < 1
        or (args.persistent_workers and not args.workers)
    ):
        parser.error("invalid batch, worker, warmup or step setting")
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("device must be CPU or CUDA")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    config = PlannerConfig(**json.loads(args.config.read_text()))
    dataset = NuPlanDataset(
        args.data_dir,
        args.manifest,
        past_neighbors=config.agent_num,
        predicted_neighbors=config.predicted_neighbor_num,
        raw_futures=args.augment,
    )
    sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        persistent_workers=args.persistent_workers,
        pin_memory=args.pin_memory,
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    model = DiffusionPlanner(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ema = ExponentialMovingAverage(model)
    startup = time.perf_counter() - started
    iterator = iter(loader)
    total_wait = total_time = samples = 0
    losses = []
    for step in range(args.warmup + args.steps):
        start = time.perf_counter()
        try:
            inputs, ego, neighbors, mask = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inputs, ego, neighbors, mask = next(iterator)
        loaded = time.perf_counter()
        inputs = {key: value.to(device) for key, value in inputs.items()}
        ego, neighbors, mask = ego.to(device), neighbors.to(device), mask.to(device)
        if args.augment:
            inputs, ego, neighbors = perturb_and_reframe(inputs, ego, neighbors)
            ego, _ = encode_future(ego, mask_padding=False)
            neighbors, mask = encode_future(neighbors, mask_padding=True)
        inputs = normalize_observations(inputs)
        result = train_step(model, optimizer, inputs, ego, neighbors, mask)
        ema.update(model)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        end = time.perf_counter()
        if step >= args.warmup:
            total_wait += loaded - start
            total_time += end - start
            samples += ego.size(0)
            losses.append(result["loss"].item())
    report = {
        "kind": "bounded_shuffled_training_throughput",
        "samples_in_manifest": len(dataset),
        "config": asdict(config),
        "device": str(device),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "persistent_workers": args.persistent_workers,
        "pin_memory": args.pin_memory,
        "augment": args.augment,
        "precision": "fp32",
        "optimizer": "AdamW",
        "ema": True,
        "warmup_steps": args.warmup,
        "timed_steps": args.steps,
        "startup_seconds_excluding_dataset_hash": startup,
        "timed_seconds": total_time,
        "loader_wait_seconds": total_wait,
        "samples": samples,
        "samples_per_second": samples / total_time,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "scope": (
            "shuffled loading, augmentation if enabled, normalization, forward, backward, "
            "clip, AdamW and EMA; excludes dataset hash, validation and checkpoint"
        ),
        "cache": "OS cache uncontrolled",
        "note": (
            "Sampler uses a dedicated RNG to compare loader settings; "
            "not bitwise identical to the training CLI sampler."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
