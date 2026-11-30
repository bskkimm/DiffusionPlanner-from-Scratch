"""CPU/Gloo distributed NPZ trainer, launched with torchrun.

This experimental path uses rank-local mean losses, as in the released trainer.
Only epoch-boundary recovery on deterministic NPZ loading is supported.
"""

import argparse
import fcntl
import hashlib
import json
import os
import random
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.data import NuPlanDataset, normalize_observations
from diffusion_planner.training import ExponentialMovingAverage, dataset_identity, estimate_progress


class LossForward(torch.nn.Module):
    """Expose the loss through DDP's forward so gradient synchronization is active."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs, ego, neighbors, mask):
        return self.model.diffusion_loss(inputs, ego, neighbors, mask)


def rng_state(device):
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic_save(state, path):
    fd, temp = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1, help="per-rank batch size")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--planning-weight", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.lr <= 0
        or args.warmup_epochs < 2
        or not 0 <= args.ema_decay < 1
    ):
        parser.error("invalid epochs, batch size, learning rate, warmup or EMA decay")
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        parser.error("launch with torchrun and at least two CPU processes")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            parser.error("CUDA requires one available GPU per local rank")
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    dist.init_process_group(
        "nccl" if args.device == "cuda" else "gloo", timeout=timedelta(seconds=120)
    )
    lock_file = None
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        cfg = PlannerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
        source = hashlib.sha256()
        for path in sorted(Path(__file__).resolve().parent.rglob("*.py")):
            source.update(str(path.relative_to(Path(__file__).resolve().parent)).encode())
            source.update(path.read_bytes())
        recipe = {
            "model": asdict(cfg),
            "world_size": world,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "warmup_epochs": args.warmup_epochs,
            "ema_decay": args.ema_decay,
            "planning_weight": args.planning_weight,
            "source_sha256": source.hexdigest(),
            "torch": str(torch.__version__),
            "protocol": "fp32-rank-local-loss-v1",
            "device": args.device,
        }
        identity = dataset_identity(args.data_dir, args.manifest, recipe)
        identities = [None] * world
        dist.all_gather_object(identities, identity)
        if any(item != identity for item in identities):
            raise ValueError("dataset or recipe differs across distributed ranks")
        dataset = NuPlanDataset(
            args.data_dir,
            args.manifest,
            past_neighbors=cfg.agent_num,
            predicted_neighbors=cfg.predicted_neighbor_num,
        )
        sampler = DistributedSampler(
            dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
        )
        loader = DataLoader(
            dataset,
            sampler=sampler,
            batch_size=args.batch_size,
            drop_last=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(args.seed + rank),
        )
        if not len(loader):
            raise ValueError("dataset is too small for one full batch per rank")
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
        model = DiffusionPlanner(cfg).to(device)
        # DDP synchronizes initial parameters from rank 0 before EMA initialization.
        wrapped = DistributedDataParallel(
            LossForward(model),
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=args.warmup_epochs - 1
        )
        fixed = torch.optim.lr_scheduler.MultiplicativeLR(optimizer, lr_lambda=lambda _: 1.0)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, fixed], milestones=[args.warmup_epochs]
        )
        ema = ExponentialMovingAverage(model, decay=args.ema_decay)
        checkpoint = Path(args.output) / "latest.pt"
        locked = [True]
        if rank == 0:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            lock_file = (checkpoint.parent / ".distributed.lock").open("a")
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                locked[0] = False
        dist.broadcast_object_list(locked, src=0)
        if not locked[0]:
            raise RuntimeError("another distributed run owns the output directory")
        if checkpoint.exists() and not args.resume:
            raise FileExistsError("checkpoint exists; use --resume or a new output directory")
        start = 0
        if args.resume:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if (
                state.get("schema") != 1
                or state.get("identity") != identity
                or state.get("world_size") != world
            ):
                raise ValueError("incompatible distributed checkpoint identity or world size")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            ema.load_state_dict(state["ema"])
            restore_rng(state["rank_rng"][rank], device)
            start = state["epoch"]
        if args.epochs <= start:
            raise ValueError("epochs must exceed checkpoint epoch")
        if rank == 0:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            session_path = (
                checkpoint.parent
                / f"session-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
            )
            session_path.write_text(
                json.dumps(
                    {
                        "recipe": recipe,
                        "identity": identity,
                        "resume_epoch": start,
                        "requested_epochs": args.epochs,
                    },
                    indent=2,
                )
                + "\n"
            )
        dist.barrier()
        started = time.monotonic()
        for epoch in range(start, args.epochs):
            sampler.set_epoch(epoch)
            model.train()
            for inputs, ego, neighbors, mask in loader:
                inputs = {key: value.to(device) for key, value in inputs.items()}
                ego, neighbors, mask = ego.to(device), neighbors.to(device), mask.to(device)
                optimizer.zero_grad(set_to_none=True)
                losses = wrapped(normalize_observations(inputs), ego, neighbors, mask)
                loss = (
                    args.planning_weight * losses["ego_planning_loss"]
                    + losses["neighbor_prediction_loss"]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                ema.update(model)
            scheduler.step()
            states = [None] * world
            dist.all_gather_object(states, rng_state(device))
            if rank == 0:
                atomic_save(
                    {
                        "schema": 1,
                        "world_size": world,
                        "identity": identity,
                        "recipe": recipe,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "ema": ema.state_dict(),
                        "epoch": epoch + 1,
                        "rank_rng": states,
                    },
                    checkpoint,
                )
                elapsed = time.monotonic() - started
                progress = estimate_progress(
                    start_epoch=start,
                    completed_epoch=epoch + 1,
                    total_epochs=args.epochs,
                    elapsed_seconds=elapsed,
                    now=datetime.now(timezone.utc),
                )
                print(
                    f"epoch {epoch + 1}/{args.epochs} rank0_loss={loss.item():.6f} "
                    f"active_seconds={elapsed:.1f} "
                    f"remaining_seconds={progress['remaining_seconds']:.1f} "
                    f"finish={progress['finish'].isoformat()} "
                    f"provisional={progress['provisional']}",
                    flush=True,
                )
            dist.barrier()
    finally:
        if lock_file is not None:
            lock_file.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
