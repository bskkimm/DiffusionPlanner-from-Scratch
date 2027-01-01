"""Practical single-process NPZ training (not the official distributed recipe)."""

import argparse
import fcntl
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from itertools import islice
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.augmentation import perturb_and_reframe
from diffusion_planner.data import NuPlanDataset, encode_future, normalize_observations
from diffusion_planner.evaluate import open_loop_metrics
from diffusion_planner.tracking import Tracker
from diffusion_planner.training import (
    ExponentialMovingAverage,
    LossAccumulator,
    accumulated_train_step,
    dataset_identity,
    diagnostic_trajectory,
    estimate_progress,
    load_checkpoint,
    retain_checkpoint,
    save_checkpoint,
    train_step,
    validate,
)


def warmup_cosine_factor(step, *, warmup_steps, decay_steps, min_factor):
    """Warm up by optimizer update, then decay once and hold the floor."""
    if step <= warmup_steps:
        return 0.1 + 0.9 * step / warmup_steps
    progress = min((step - warmup_steps) / decay_steps, 1.0)
    return min_factor + (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress)) / 2.0


def cosine_decay_updates(*, sample_count, batch_size, accumulation_steps, warmup_steps, end_epoch):
    """Return cosine updates needed to reach the floor at the chosen epoch end."""
    if min(sample_count, batch_size, accumulation_steps, warmup_steps, end_epoch) < 1:
        raise ValueError("sample count, batch, accumulation, warmup and end epoch must be positive")
    updates_per_epoch = math.ceil(sample_count / (batch_size * accumulation_steps))
    decay_updates = updates_per_epoch * end_epoch - warmup_steps
    if decay_updates < 1:
        raise ValueError("warmup must finish before the requested cosine end epoch")
    return decay_updates


def should_retain_epoch(epoch, *, first_epochs, every_epochs):
    """Keep early epochs and optional periodic checkpoints without duplication."""
    return epoch > 0 and (
        epoch <= first_epochs or (every_epochs is not None and epoch % every_epochs == 0)
    )


def select_primary_open_loop_metrics(open_loop, seed):
    """Select overall ADE/FDE for the first configured seed."""
    return open_loop[str(seed)]["all"]


def configure_compilation(model, *, enabled):
    """Compile in place, retaining native checkpoint keys."""
    if enabled:
        model.compile()


def manifest_sources(manifest):
    """Return source hashes encoded in prepared-cache manifest paths."""
    names = json.loads(Path(manifest).read_text())
    sources = set()
    for name in names:
        parts = Path(name).parts
        if (
            len(parts) >= 4
            and parts[-4] == "shards"
            and parts[-3] in {"train", "validation"}
            and len(parts[-2]) == 64
            and all(character in "0123456789abcdef" for character in parts[-2])
        ):
            sources.add(parts[-2])
        elif (
            len(parts) >= 3
            and parts[-3] == "shards"
            and len(parts[-2]) == 64
            and all(character in "0123456789abcdef" for character in parts[-2])
        ):
            sources.add(parts[-2])
    return sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--val-manifest", help="optional disjoint validation split")
    parser.add_argument(
        "--validation-seed", type=int, help="reuse this validation noise seed at every epoch"
    )
    parser.add_argument(
        "--open-loop-manifest",
        help="optional fixed development manifest for per-epoch open-loop metrics",
    )
    parser.add_argument(
        "--open-loop-seeds",
        type=int,
        nargs="+",
        default=[17, 42, 123],
        help=("fixed diagnostic seeds; only the first seed's overall ADE/FDE are logged"),
    )
    parser.add_argument("--open-loop-steps", type=int, default=10)
    parser.add_argument("--open-loop-temperature", type=float, default=0.5)
    parser.add_argument("--open-loop-near-meters", type=float, default=2.0)
    parser.add_argument("--open-loop-batch-size", type=int, default=8)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", help="JSON PlannerConfig overrides")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--fused-adamw", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--planning-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        help="optional optimizer-update warmup; replaces epoch-based warmup",
    )
    parser.add_argument(
        "--decay-steps", type=int, help="optional cosine decay length in optimizer updates"
    )
    parser.add_argument(
        "--cosine-end-epoch",
        type=int,
        help=(
            "derive cosine decay updates from the training manifest to reach the floor "
            "at this epoch end"
        ),
    )
    parser.add_argument(
        "--min-lr-factor", type=float, default=0.1, help="cosine-decay floor as a fraction of lr"
    )
    parser.add_argument(
        "--checkpoint-steps",
        type=int,
        help="checkpoint every N optimizer updates within an epoch",
    )
    parser.add_argument(
        "--retain-every-epochs",
        type=int,
        help="retain a full checkpoint every N completed epochs in output/epochs",
    )
    parser.add_argument(
        "--retain-first-epochs",
        type=int,
        default=0,
        help="retain full checkpoints for the first N completed epochs",
    )
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--augment", action="store_true", help="apply ego perturbation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mlflow-uri", help="optional MLflow tracking URI")
    parser.add_argument(
        "--log-checkpoint", action="store_true", help="upload epoch checkpoints to MLflow"
    )
    parser.add_argument(
        "--log-trajectory", action="store_true", help="upload an open-loop diagnostic SVG"
    )
    args = parser.parse_args(argv)
    if args.log_checkpoint and not args.mlflow_uri:
        parser.error("--log-checkpoint requires --mlflow-uri")
    if args.log_trajectory and not args.mlflow_uri:
        parser.error("--log-trajectory requires --mlflow-uri")
    if args.validation_seed is not None and not args.val_manifest:
        parser.error("--validation-seed requires --val-manifest")
    if args.validation_seed is not None and not -(2**63) <= args.validation_seed < 2**64:
        parser.error("--validation-seed must be in the PyTorch seed range")
    if (
        args.open_loop_steps < 2
        or args.open_loop_batch_size < 1
        or not args.open_loop_seeds
        or len(set(args.open_loop_seeds)) != len(args.open_loop_seeds)
        or any(not -(2**63) <= seed < 2**64 for seed in args.open_loop_seeds)
        or not math.isfinite(args.open_loop_temperature)
        or args.open_loop_temperature < 0
        or not math.isfinite(args.open_loop_near_meters)
        or args.open_loop_near_meters <= 0
    ):
        parser.error("invalid open-loop monitoring settings")
    if args.persistent_workers and args.workers < 1:
        parser.error("--persistent-workers requires at least one worker")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if not math.isfinite(args.planning_weight) or args.planning_weight < 0:
        parser.error("planning weight must be finite and nonnegative")
    if args.decay_steps is not None and args.warmup_steps is None:
        parser.error("--decay-steps requires --warmup-steps")
    if args.cosine_end_epoch is not None:
        if args.warmup_steps is None:
            parser.error("--cosine-end-epoch requires --warmup-steps")
        if args.decay_steps is not None:
            parser.error("--cosine-end-epoch cannot be combined with --decay-steps")
        if not 1 <= args.cosine_end_epoch <= args.epochs:
            parser.error("--cosine-end-epoch must be between 1 and --epochs")
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.accumulation_steps < 1
        or args.workers < 0
        or args.prefetch_factor < 1
        or args.warmup_epochs < 2
        or (args.warmup_steps is not None and args.warmup_steps < 1)
        or (args.decay_steps is not None and args.decay_steps < 1)
        or not 0 <= args.min_lr_factor <= 1
        or (args.checkpoint_steps is not None and args.checkpoint_steps < 1)
        or (args.retain_every_epochs is not None and args.retain_every_epochs < 1)
        or args.retain_first_epochs < 0
        or not 0 <= args.ema_decay < 1
    ):
        parser.error("invalid epochs, batch size, worker, warmup, checkpoint interval or EMA decay")
    if args.cosine_end_epoch is not None:
        manifest_names = json.loads(Path(args.manifest).read_text())
        if not isinstance(manifest_names, list):
            parser.error("training manifest must contain a JSON list")
        try:
            args.decay_steps = cosine_decay_updates(
                sample_count=len(manifest_names),
                batch_size=args.batch_size,
                accumulation_steps=args.accumulation_steps,
                warmup_steps=args.warmup_steps,
                end_epoch=args.cosine_end_epoch,
            )
        except ValueError as exc:
            parser.error(str(exc))
    config = PlannerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    if args.augment and config.future_len < 21:
        parser.error("augmentation requires at least 21 future steps at 10 Hz")
    source_hash = hashlib.sha256()
    package_dir = Path(__file__).resolve().parent
    for source in sorted(package_dir.rglob("*.py")):
        source_hash.update(str(source.relative_to(package_dir)).encode())
        source_hash.update(source.read_bytes())
    recipe = {
        "model": asdict(config),
        "source_sha256": source_hash.hexdigest(),
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "fused_adamw": args.fused_adamw,
        "precision": args.precision,
        "compile_model": args.compile_model,
        "lr": args.lr,
        "planning_weight": args.planning_weight,
        "seed": args.seed,
        "validation_seed": args.validation_seed,
        "device": args.device,
        "workers": args.workers,
        "persistent_workers": args.persistent_workers,
        "pin_memory": args.pin_memory,
        "prefetch_factor": args.prefetch_factor,
        "optimizer": "AdamW",
        "warmup_epochs": args.warmup_epochs,
        "warmup_steps": args.warmup_steps,
        "decay_steps": args.decay_steps,
        "min_lr_factor": args.min_lr_factor,
        "checkpoint_steps": args.checkpoint_steps,
        "ema_decay": args.ema_decay,
        "augment": args.augment,
    }
    train_hashes: set[str] = set()
    val_hashes: set[str] = set()
    open_loop_hashes: set[str] = set()
    if args.val_manifest:
        validation_identity = dataset_identity(
            args.data_dir, args.val_manifest, {"split": "validation"}, files_out=val_hashes
        )
        recipe["validation_identity"] = validation_identity
    if args.open_loop_manifest:
        monitor_recipe = {
            "split": "open_loop_monitor",
            "seeds": args.open_loop_seeds,
            "steps": args.open_loop_steps,
            "temperature": args.open_loop_temperature,
            "near_meters": args.open_loop_near_meters,
        }
        monitor_identity = dataset_identity(
            args.data_dir,
            args.open_loop_manifest,
            monitor_recipe,
            files_out=open_loop_hashes,
        )
        if train_hashes & open_loop_hashes:
            raise ValueError("training and open-loop manifests contain identical files")
        train_sources = manifest_sources(args.manifest)
        monitor_sources = manifest_sources(args.open_loop_manifest)
        if train_sources & monitor_sources:
            raise ValueError("training and open-loop manifests share source logs")
        recipe["open_loop_monitor"] = {
            "identity": monitor_identity,
            "seeds": args.open_loop_seeds,
            "steps": args.open_loop_steps,
            "temperature": args.open_loop_temperature,
            "near_meters": args.open_loop_near_meters,
            "batch_size": args.open_loop_batch_size,
        }
    identity = dataset_identity(args.data_dir, args.manifest, recipe, files_out=train_hashes)
    if train_hashes & val_hashes:
        raise ValueError("training and validation manifests contain identical files")
    if train_hashes & open_loop_hashes:
        raise ValueError("training and open-loop manifests contain identical files")
    output = Path(args.output)
    checkpoint = output / "latest.pt"
    output.mkdir(parents=True, exist_ok=True)
    # Share the distributed trainer's advisory lock to prevent mixed-mode writers.
    with (output / ".distributed.lock").open("a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another training run owns the output directory") from exc
        _run_locked(args, config, identity, output, checkpoint, parser, recipe)


def _run_locked(args, config, identity, output, checkpoint, parser, recipe):
    """Run with the output lock held from checkpoint inspection through completion."""
    if checkpoint.exists() and not args.resume:
        raise FileExistsError("checkpoint exists; use --resume or a new output directory")
    if args.resume and not checkpoint.is_file():
        raise FileNotFoundError("cannot resume: latest.pt is missing")
    dataset = NuPlanDataset(
        args.data_dir,
        args.manifest,
        past_neighbors=config.agent_num,
        predicted_neighbors=config.predicted_neighbor_num,
        raw_futures=args.augment,
    )
    validation_loader = None
    if args.val_manifest:
        validation_dataset = NuPlanDataset(
            args.data_dir,
            args.val_manifest,
            past_neighbors=config.agent_num,
            predicted_neighbors=config.predicted_neighbor_num,
        )
        validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
        )
    open_loop_dataset = None
    if args.open_loop_manifest:
        open_loop_dataset = NuPlanDataset(
            args.data_dir,
            args.open_loop_manifest,
            past_neighbors=config.agent_num,
            predicted_neighbors=config.predicted_neighbor_num,
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.precision == "bf16":
        if device.type not in ("cpu", "cuda"):
            parser.error("bf16 autocast supports only CPU and CUDA devices")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                parser.error("bf16 CUDA requires an available CUDA device")
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    parser.error("bf16 is not supported by this CUDA device")
    model = DiffusionPlanner(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.fused_adamw)
    if args.decay_steps is not None:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=partial(
                warmup_cosine_factor,
                warmup_steps=args.warmup_steps,
                decay_steps=args.decay_steps,
                min_factor=args.min_lr_factor,
            ),
        )
    elif args.warmup_steps is not None:
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=args.warmup_steps
        )
    else:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=args.warmup_epochs - 1
        )
        fixed = torch.optim.lr_scheduler.MultiplicativeLR(optimizer, lr_lambda=lambda _: 1.0)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, fixed], milestones=[args.warmup_epochs]
        )
    ema = ExponentialMovingAverage(model, decay=args.ema_decay)
    start, resume_progress = (
        load_checkpoint(
            checkpoint,
            model,
            optimizer,
            identity=identity,
            scheduler=scheduler,
            ema=ema,
            return_progress=True,
        )
        if args.resume
        else (0, None)
    )
    if resume_progress is not None and args.checkpoint_steps is None:
        raise ValueError("partial-epoch checkpoint requires step checkpointing")
    if resume_progress is not None and (
        not isinstance(resume_progress, dict)
        or set(resume_progress) != {"samples", "updates", "losses"}
    ):
        raise ValueError("invalid partial-epoch checkpoint progress")
    retention_due = should_retain_epoch(
        start, first_epochs=args.retain_first_epochs, every_epochs=args.retain_every_epochs
    )
    recover_final = (
        args.resume and resume_progress is None and retention_due and args.epochs == start
    )
    if args.epochs < start or (args.epochs == start and not recover_final):
        raise ValueError("epochs must exceed the checkpoint epoch")
    if args.resume and resume_progress is None and retention_due:
        retained = output / "epochs" / f"epoch-{start:06d}.pt"
        if retained.exists():
            with retained.open("rb") as existing, checkpoint.open("rb") as latest:
                if (
                    hashlib.file_digest(existing, "sha256").digest()
                    != hashlib.file_digest(latest, "sha256").digest()
                ):
                    raise FileExistsError(f"retained checkpoint differs from latest: {retained}")
        else:
            retain_checkpoint(checkpoint, retained)
            print(f"retained_checkpoint_recovered={retained}", flush=True)
    if recover_final:
        print(f"requested epochs already completed: {start}", flush=True)
        return
    configure_compilation(model, enabled=args.compile_model)
    output.mkdir(parents=True, exist_ok=True)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", None
    session = {
        "identity": identity,
        "recipe": recipe,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "code_revision": revision,
        "code_dirty": dirty,
        "initialization": "random" if not args.resume else "checkpoint",
        "retain_every_epochs": args.retain_every_epochs,
        "retain_first_epochs": args.retain_first_epochs,
        "precision": args.precision,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "resume_epoch": start,
        "resume_samples_in_epoch": resume_progress["samples"] if resume_progress else 0,
        "requested_epochs": args.epochs,
    }
    session_path = output / f"session-{uuid4().hex}.json"
    session_path.write_text(json.dumps(session, indent=2) + "\n")
    if args.checkpoint_steps is not None:
        loader = None  # Rebuilt from a deterministic permutation for each epoch.
    elif args.persistent_workers:
        # Worker startup must not consume the global RNG used by RandomSampler and training.
        worker_generator = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=RandomSampler(dataset),
            num_workers=args.workers,
            pin_memory=args.pin_memory,
            persistent_workers=True,
            generator=worker_generator,
            prefetch_factor=args.prefetch_factor,
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor if args.workers else None,
        )
    started = time.monotonic()
    wall_started = datetime.now(timezone.utc)
    tracker = Tracker(args.mlflow_uri)
    tracker.start(
        {
            "identity": identity,
            "seed": args.seed,
            "validation_seed": args.validation_seed
            if args.validation_seed is not None
            else "epoch-derived",
            "device": args.device,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "persistent_workers": args.persistent_workers,
            "accumulation_steps": args.accumulation_steps,
            "effective_batch_size": args.batch_size * args.accumulation_steps,
            "fused_adamw": args.fused_adamw,
            "compile_model": args.compile_model,
            "lr": args.lr,
            "resume_epoch": start,
            "retain_every_epochs": args.retain_every_epochs or "disabled",
            "retain_first_epochs": args.retain_first_epochs,
            "code_revision": revision,
            "code_dirty": str(dirty),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "precision": args.precision,
            "initialization": session["initialization"],
            "requested_epochs": args.epochs,
            "validation_identity": recipe.get("validation_identity", "none"),
            "open_loop_monitor_identity": recipe.get("open_loop_monitor", {}).get(
                "identity", "none"
            ),
            "optimizer": recipe["optimizer"],
            "augmentation": args.augment,
        }
    )
    status = "FAILED"
    partial_epoch_seconds = None
    try:
        tracker.log_artifact(session_path, artifact_path="provenance")
        for epoch in range(start, args.epochs):
            epoch_started = time.monotonic()
            epoch_losses = LossAccumulator()
            offset = 0
            updates = 0
            if args.checkpoint_steps is not None:
                if epoch == start and resume_progress is not None:
                    offset = resume_progress["samples"]
                    updates = resume_progress["updates"]
                    saved_losses = resume_progress["losses"]
                    if (
                        not isinstance(offset, int)
                        or isinstance(offset, bool)
                        or not isinstance(updates, int)
                        or isinstance(updates, bool)
                        or not isinstance(saved_losses, dict)
                        or not 0 < offset < len(dataset)
                        or updates < 1
                        or offset != updates * args.batch_size * args.accumulation_steps
                        or saved_losses.keys() != vars(epoch_losses).keys()
                        or saved_losses["_samples"] != offset
                    ):
                        raise ValueError("invalid partial-epoch checkpoint progress")
                    vars(epoch_losses).update(saved_losses)
                epoch_seed = (args.seed + epoch) % (1 << 64)
                permutation_generator = torch.Generator().manual_seed(epoch_seed)
                indices = torch.randperm(len(dataset), generator=permutation_generator).tolist()
                worker_generator = torch.Generator().manual_seed(epoch_seed)
                loader = DataLoader(
                    Subset(dataset, indices[offset:]),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.workers,
                    pin_memory=args.pin_memory,
                    persistent_workers=args.persistent_workers,
                    generator=worker_generator,
                    prefetch_factor=args.prefetch_factor if args.workers else None,
                )
            batches = iter(loader)
            while group := list(islice(batches, args.accumulation_steps)):
                prepared = []
                for inputs, ego, neighbors, mask in group:
                    prepare_device = device if args.accumulation_steps == 1 else torch.device("cpu")
                    inputs = {key: value.to(prepare_device) for key, value in inputs.items()}
                    ego, neighbors, mask = (
                        ego.to(prepare_device),
                        neighbors.to(prepare_device),
                        mask.to(prepare_device),
                    )
                    if args.augment:
                        inputs, ego, neighbors = perturb_and_reframe(inputs, ego, neighbors)
                        ego, _ = encode_future(ego, mask_padding=False)
                        neighbors, mask = encode_future(neighbors, mask_padding=True)
                    inputs = normalize_observations(inputs)
                    prepared.append((inputs, ego, neighbors, mask))
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"
                ):
                    if args.accumulation_steps == 1:
                        losses_list = [
                            train_step(
                                model, optimizer, *prepared[0], planning_weight=args.planning_weight
                            )
                        ]
                    else:
                        losses_list = accumulated_train_step(
                            model, optimizer, prepared, planning_weight=args.planning_weight
                        )
                ema.update(model)
                if args.warmup_steps is not None:
                    scheduler.step()
                for (_, ego, _, mask), losses in zip(prepared, losses_list, strict=True):
                    epoch_losses.add(
                        losses, batch_size=ego.size(0), valid_neighbors=int((~mask).sum().item())
                    )
                if args.checkpoint_steps is not None:
                    updates += 1
                    offset += sum(ego.size(0) for _, ego, _, _ in prepared)
                    if updates % args.checkpoint_steps == 0 and offset < len(dataset):
                        save_checkpoint(
                            checkpoint,
                            model,
                            optimizer,
                            epoch=epoch,
                            identity=identity,
                            scheduler=scheduler,
                            ema=ema,
                            progress={
                                "samples": offset,
                                "updates": updates,
                                "losses": vars(epoch_losses).copy(),
                            },
                        )
                        running = epoch_losses.summary(planning_weight=args.planning_weight)
                        print(
                            f"epoch {epoch + 1}/{args.epochs} checkpoint_updates={updates} "
                            f"samples={offset}/{len(dataset)} "
                            f"learning_rate={optimizer.param_groups[0]['lr']:.8g} "
                            f"running_loss={running['loss']:.6f}",
                            flush=True,
                        )
            training = epoch_losses.summary(planning_weight=args.planning_weight)
            validation = (
                validate(
                    model,
                    validation_loader,
                    device=device,
                    seed=args.seed + epoch
                    if args.validation_seed is None
                    else args.validation_seed,
                    planning_weight=args.planning_weight,
                )
                if validation_loader is not None
                else None
            )
            open_loop = (
                open_loop_metrics(
                    model,
                    open_loop_dataset,
                    device=device,
                    batch_size=args.open_loop_batch_size,
                    seeds=args.open_loop_seeds,
                    steps=args.open_loop_steps,
                    temperature=args.open_loop_temperature,
                    near_meters=args.open_loop_near_meters,
                )
                if open_loop_dataset is not None
                else None
            )
            if args.warmup_steps is None:
                scheduler.step()
            save_checkpoint(
                checkpoint,
                model,
                optimizer,
                epoch=epoch + 1,
                identity=identity,
                scheduler=scheduler,
                ema=ema,
            )
            if should_retain_epoch(
                epoch + 1,
                first_epochs=args.retain_first_epochs,
                every_epochs=args.retain_every_epochs,
            ):
                retained = output / "epochs" / f"epoch-{epoch + 1:06d}.pt"
                retain_checkpoint(checkpoint, retained)
                print(f"retained_checkpoint={retained}", flush=True)
            if args.log_checkpoint:
                tracker.log_artifact(checkpoint, artifact_path=f"checkpoints/epoch-{epoch + 1}")
            if args.log_trajectory:
                if validation_loader is not None:
                    diagnostic_loader = validation_loader
                elif args.checkpoint_steps is not None:
                    diagnostic_loader = DataLoader(
                        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
                    )
                else:
                    diagnostic_loader = loader
                svg = diagnostic_trajectory(model, diagnostic_loader, device=device, seed=args.seed)
                image_path = output / f"diagnostic-trajectory-epoch-{epoch + 1}.svg"
                image_path.write_text(svg, encoding="utf-8")
                tracker.log_artifact(image_path, artifact_path="diagnostic_trajectory")
            elapsed = time.monotonic() - started
            wall_elapsed = (datetime.now(timezone.utc) - wall_started).total_seconds()
            estimate_start, estimate_elapsed = start, elapsed
            if resume_progress is not None:
                if epoch == start:
                    partial_epoch_seconds = elapsed
                    remaining_fraction = 1 - resume_progress["samples"] / len(dataset)
                    estimate_elapsed = elapsed / remaining_fraction
                else:
                    estimate_start = start + 1
                    estimate_elapsed = elapsed - partial_epoch_seconds
            progress = estimate_progress(
                start_epoch=estimate_start,
                completed_epoch=epoch + 1,
                total_epochs=args.epochs,
                elapsed_seconds=estimate_elapsed,
                now=datetime.now(timezone.utc),
            )
            primary_metrics = {"loss": training["loss"]}
            if validation is not None:
                primary_metrics["validation_loss"] = validation["loss"]
            if open_loop is not None and args.open_loop_seeds:
                primary = select_primary_open_loop_metrics(open_loop, args.open_loop_seeds[0])
                primary_metrics["open_loop_seed_" + str(args.open_loop_seeds[0]) + "_all_ade_m"] = (
                    primary["ade_m"]
                )
                primary_metrics["open_loop_seed_" + str(args.open_loop_seeds[0]) + "_all_fde_m"] = (
                    primary["fde_m"]
                )
            tracker.log(
                primary_metrics,
                step=epoch + 1,
                tags={
                    "finish_utc": progress["finish"].isoformat(),
                    "estimate_provisional": str(progress["provisional"]),
                    "estimate_updated_utc": progress["updated_at"].isoformat(),
                    **(
                        {
                            "diagnostic_trajectory_split": (
                                "validation" if validation_loader is not None else "training"
                            ),
                            "diagnostic_trajectory_protocol": (
                                "open-loop DPM-Solver++, 10 steps, temperature 0.5, "
                                f"seed {args.seed}, model weights"
                            ),
                        }
                        if args.log_trajectory
                        else {}
                    ),
                    "dashboard.completed_epochs": str(progress["completed_epochs"]),
                    "dashboard.total_epochs": str(progress["total_epochs"]),
                    "dashboard.active_seconds": str(elapsed),
                    "dashboard.remaining_seconds": str(progress["remaining_seconds"]),
                    "dashboard.epoch_seconds": str(time.monotonic() - epoch_started),
                    "dashboard.open_loop_seed": str(args.open_loop_seeds[0]),
                    "dashboard.future_steps": str(config.future_len),
                    "dashboard.sample_rate_hz": "10",
                },
            )
            if validation is not None:
                validation_seed = (
                    args.seed + epoch if args.validation_seed is None else args.validation_seed
                )
                print(
                    f"validation_loss={validation['loss']:.6f} validation_seed={validation_seed}",
                    flush=True,
                )
            if open_loop is not None:
                print("open_loop_metrics=" + json.dumps(open_loop, sort_keys=True), flush=True)
            print(
                f"epoch {epoch + 1}/{args.epochs} loss={training['loss']:.6f} "
                f"active_seconds={elapsed:.1f} wall_seconds={wall_elapsed:.1f} "
                f"epoch_seconds={time.monotonic() - epoch_started:.1f} "
                f"remaining_seconds={progress['remaining_seconds']:.1f} "
                f"finish={progress['finish'].isoformat()} provisional={progress['provisional']}",
                flush=True,
            )
        status = "FINISHED"
    finally:
        tracker.close(status=status)


if __name__ == "__main__":
    main()
