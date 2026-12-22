"""Training steps, epoch metrics, and checkpoint utilities."""

import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch


class ExponentialMovingAverage:
    """Keep a detached moving average of all floating-point model state."""

    def __init__(self, model, decay: float = 0.999):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1 - self.decay)
            else:
                self.shadow[key].copy_(value)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state):
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA model state mismatch")
        for key, value in state.items():
            self.shadow[key].copy_(value)


def save_checkpoint(
    path,
    model,
    optimizer,
    *,
    epoch: int,
    identity: str,
    scheduler=None,
    ema=None,
    progress=None,
) -> None:
    """Atomically store model, optimizer, random state and optional partial-epoch progress."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "identity": identity,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "ema": ema.state_dict() if ema else None,
        "progress": progress,
    }
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def retain_checkpoint(source, destination) -> None:
    """Publish a byte-identical checkpoint copy without overwriting an existing file."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".retained-", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as target, source.open("rb") as original:
            shutil.copyfileobj(original, target)
            target.flush()
            os.fsync(target.fileno())
        # Linking a completed temporary file publishes atomically and fails if
        # destination already exists, including a racing writer.
        os.link(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(
    path,
    model,
    optimizer,
    *,
    identity: str,
    scheduler=None,
    ema=None,
    return_progress=False,
) -> int | tuple[int, dict | None]:
    """Restore a trusted checkpoint after verifying its recipe/data identity.

    PyTorch pickle checkpoints must only be loaded from trusted sources. Partial
    checkpoints require the caller to explicitly request and restore progress.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("checkpoint identity does not match the current recipe/data")
    if state.get("progress") is not None and not return_progress:
        raise ValueError("partial-epoch checkpoint requires a compatible trainer")
    if (scheduler is None) != (state.get("scheduler") is None) or (ema is None) != (
        state.get("ema") is None
    ):
        raise ValueError("checkpoint scheduler/EMA configuration mismatch")
    if state["cuda_rng"] is not None and not torch.cuda.is_available():
        raise RuntimeError("checkpoint requires CUDA random state")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    if ema is not None:
        ema.load_state_dict(state["ema"])
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if state["cuda_rng"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint requires CUDA random state")
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return (state["epoch"], state.get("progress")) if return_progress else state["epoch"]


def train_step(
    model,
    optimizer,
    inputs,
    ego_future,
    neighbor_future,
    neighbor_mask,
    *,
    planning_weight: float = 1.0,
    max_grad_norm: float = 5.0,
):
    """Run one actual diffusion objective, backward pass and optimizer update.

    Observations must already be normalized and future targets encoded.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = model.diffusion_loss(inputs, ego_future, neighbor_future, neighbor_mask)
    total = planning_weight * losses["ego_planning_loss"] + losses["neighbor_prediction_loss"]
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite training loss")
    total.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    return {
        **{name: value.detach() for name, value in losses.items()},
        "loss": total.detach(),
        "gradient_norm": gradient_norm.detach(),
    }


def accumulated_train_step(model, optimizer, batches, *, planning_weight=1.0, max_grad_norm=5.0):
    """Update once using separately normalized ego samples and valid neighbor points."""
    if not batches:
        raise ValueError("an accumulation group cannot be empty")
    samples = sum(ego.size(0) for _, ego, _, _ in batches)
    valid_points = sum(int((~mask).sum().item()) for _, _, _, mask in batches)
    if not samples:
        raise ValueError("an accumulation group cannot contain zero samples")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    results = []
    for inputs, ego, neighbors, mask in batches:
        device = next(model.parameters()).device
        inputs = {name: value.to(device) for name, value in inputs.items()}
        ego, neighbors, mask = ego.to(device), neighbors.to(device), mask.to(device)
        losses = model.diffusion_loss(inputs, ego, neighbors, mask)
        total = planning_weight * losses["ego_planning_loss"] * (ego.size(0) / samples)
        if valid_points:
            total = total + losses["neighbor_prediction_loss"] * (
                int((~mask).sum().item()) / valid_points
            )
        if not torch.isfinite(total):
            raise FloatingPointError("non-finite training loss")
        total.backward()
        results.append({name: value.detach() for name, value in losses.items()})
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm, error_if_nonfinite=True
    ).detach()
    optimizer.step()
    for result in results:
        result["gradient_norm"] = gradient_norm
    return results


class LossAccumulator:
    """Average ego and gradient metrics by sample, and neighbor loss by valid future point."""

    def __init__(self) -> None:
        self._samples = 0
        self._ego_loss_sum = 0.0
        self._valid_neighbor_points = 0
        self._neighbor_loss_sum = 0.0
        self._gradient_samples = 0
        self._gradient_norm_sum = 0.0

    def add(
        self, losses: dict[str, torch.Tensor], *, batch_size: int, valid_neighbors: int
    ) -> None:
        self._samples += batch_size
        self._ego_loss_sum += losses["ego_planning_loss"].item() * batch_size
        self._valid_neighbor_points += valid_neighbors
        self._neighbor_loss_sum += losses["neighbor_prediction_loss"].item() * valid_neighbors
        if "gradient_norm" in losses:
            self._gradient_samples += batch_size
            self._gradient_norm_sum += losses["gradient_norm"].item() * batch_size

    def summary(self, *, planning_weight: float) -> dict[str, float]:
        if not self._samples:
            raise ValueError("cannot summarize losses for an empty loader")
        ego = self._ego_loss_sum / self._samples
        neighbor = self._neighbor_loss_sum / max(1, self._valid_neighbor_points)
        result = {
            "ego_planning_loss": ego,
            "neighbor_prediction_loss": neighbor,
            "loss": planning_weight * ego + neighbor,
        }
        if self._gradient_samples:
            result["gradient_norm"] = self._gradient_norm_sum / self._gradient_samples
        return result


def dataset_identity(data_dir, manifest, recipe: dict, *, files_out: set[str] | None = None) -> str:
    """Hash ordered split contents and the resolved recipe before training/resume."""
    import hashlib
    import json

    root = Path(data_dir).resolve()
    names = json.loads(Path(manifest).read_text())
    if not isinstance(names, list) or not names:
        raise ValueError("manifest must be a nonempty JSON list")
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode())
    for name in names:
        if not isinstance(name, str) or not (root / name).resolve().is_relative_to(root):
            raise ValueError("manifest paths must be relative to data directory")
        digest.update(json.dumps(name).encode())
        sample_digest = hashlib.sha256() if files_out is not None else None
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                if sample_digest is not None:
                    sample_digest.update(chunk)
        if sample_digest is not None and files_out is not None:
            files_out.add(sample_digest.hexdigest())
    return digest.hexdigest()


def estimate_progress(*, start_epoch, completed_epoch, total_epochs, elapsed_seconds, now):
    """Estimate remaining work using current-session epoch time, including checkpoints."""
    from datetime import timedelta

    completed = completed_epoch - start_epoch
    if completed <= 0 or completed_epoch > total_epochs or elapsed_seconds < 0:
        raise ValueError("invalid progress")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    remaining = elapsed_seconds / completed * (total_epochs - completed_epoch)
    return {
        "completed_epochs": completed_epoch,
        "total_epochs": total_epochs,
        "fraction_complete": completed_epoch / total_epochs,
        "updated_at": now,
        "remaining_seconds": remaining,
        "finish": now + timedelta(seconds=remaining),
        "provisional": completed < 2,
    }


def validate(model, loader, *, device: torch.device, seed: int, planning_weight: float = 1.0):
    """Compute deterministic diagnostic diffusion losses without advancing training RNG."""
    from diffusion_planner.data import normalize_observations

    was_training = model.training
    model.eval()
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    metrics = LossAccumulator()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for inputs, ego, neighbors, mask in loader:
                inputs = normalize_observations(
                    {name: value.to(device) for name, value in inputs.items()}
                )
                losses = model.diffusion_loss(
                    inputs, ego.to(device), neighbors.to(device), mask.to(device)
                )
                metrics.add(
                    losses, batch_size=ego.size(0), valid_neighbors=int((~mask).sum().item())
                )
    finally:
        model.train(was_training)
    return metrics.summary(planning_weight=planning_weight)


def trajectory_svg(predicted, target, valid, *, label="neighbor"):
    """Render valid trajectory points in the shared local coordinate frame, in meters."""
    if predicted.shape != target.shape or predicted.ndim != 2 or predicted.shape[1] != 2:
        raise ValueError("trajectory coordinates must have matching (time, 2) shapes")
    if valid.shape != predicted.shape[:1] or valid.dtype != torch.bool or not valid.any():
        raise ValueError("trajectory must contain at least one valid point")
    valid = valid.detach().cpu()
    predicted, target = predicted.detach().cpu()[valid], target.detach().cpu()[valid]
    if not torch.isfinite(predicted).all() or not torch.isfinite(target).all():
        raise ValueError("valid trajectory coordinates must be finite")
    points = torch.cat((predicted, target))
    low, high = points.min(dim=0).values, points.max(dim=0).values
    center = (low + high) / 2
    scale = 320 / max(float((high - low).max()), 1.0)

    def markers(values, color):
        return "".join(
            f'<circle cx="{200 + (float(x) - float(center[0])) * scale:.2f}" '
            f'cy="{220 - (float(y) - float(center[1])) * scale:.2f}" r="3" fill="{color}"/>'
            for x, y in values
        )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="440" '
        'viewBox="0 0 400 440"><rect width="400" height="440" fill="white"/>'
        f'<text x="12" y="20">Open-loop diagnostic: {label} (meters)</text>'
        '<text x="12" y="40" fill="#1769aa">prediction</text>'
        '<text x="110" y="40" fill="#b3261e">label</text>'
        '<text x="12" y="430">x right, y up; equal scale</text>'
        + markers(predicted, "#1769aa")
        + markers(target, "#b3261e")
        + "</svg>"
    )


def diagnostic_trajectory(model, loader, *, device, seed):
    """Sample a reproducible diagnostic without changing training RNG or model mode."""
    from diffusion_planner.data import normalize_observations
    from diffusion_planner.sampling import sample_dpm_solver

    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            inputs, ego, neighbors, mask = next(iter(loader))
            inputs = normalize_observations(
                {name: value.to(device) for name, value in inputs.items()}
            )
            encoded, output = model(inputs)
            current = output["current_states"]
            cfg = model.config
            noise = (
                torch.randn(
                    current.shape[0], cfg.participant_num, cfg.future_len + 1, 4, device=device
                )
                * 0.5
            )
            sampled = sample_dpm_solver(model, encoded, inputs, current, noise, steps=10)
            trajectory = model.normalizer.inverse(sampled[:, :, 1:])
            valid_neighbors = (~mask[0]).any(dim=-1)
            if valid_neighbors.any():
                index = int(valid_neighbors.nonzero()[0, 0])
                return trajectory_svg(
                    trajectory[0, index + 1, :, :2],
                    neighbors[0, index, :, :2],
                    ~mask[0, index],
                    label="neighbor",
                )
            return trajectory_svg(
                trajectory[0, 0, :, :2],
                ego[0, :, :2],
                torch.ones(ego.shape[1], dtype=torch.bool),
                label="ego",
            )
    finally:
        model.train(was_training)
