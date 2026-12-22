"""Compare checkpoints on fixed-noise, grouped open-loop diagnostics.

This measures displacement on prepared scenes, not official nuPlan scores.
Checkpoints are pickle-based and must be trusted by the caller.
"""

import argparse
import hashlib
import json
import math
import platform
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.data import NuPlanDataset, normalize_observations
from diffusion_planner.sampling import sample_dpm_solver
from diffusion_planner.training import dataset_identity


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_groups(values):
    groups = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not path or name in groups:
            raise ValueError("groups must have unique safe names in NAME=MANIFEST form")
        groups[name] = Path(path)
    return groups


def source_group(name):
    """Read a prepared-cache source digest, or mark an unrecognized path unknown."""
    parts = Path(name).parts
    if (
        len(parts) >= 4
        and parts[-4] == "shards"
        and parts[-3] in {"train", "validation"}
        and re.fullmatch(r"[0-9a-f]{64}", parts[-2])
    ):
        return parts[-2]
    if len(parts) >= 3 and parts[-3] == "shards" and re.fullmatch(r"[0-9a-f]{64}", parts[-2]):
        return parts[-2]
    return "unknown"


def score(model, dataset, *, seed, device, batch_size, steps, temperature, near_meters):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    totals = defaultdict(lambda: [0, 0.0, 0.0])
    position = 0
    for inputs, ego, _, _ in loader:
        count = ego.size(0)
        noise = (
            torch.randn(
                count,
                model.config.participant_num,
                model.config.future_len + 1,
                4,
                generator=generator,
            )
            * temperature
        )
        normalized = normalize_observations(
            {key: value.to(device) for key, value in inputs.items()}
        )
        with torch.no_grad():
            encoded, output = model(normalized)
            prediction = sample_dpm_solver(
                model, encoded, normalized, output["current_states"], noise.to(device), steps=steps
            )
            trajectory = model.normalizer.inverse(prediction[:, :, 1:])[:, 0, :, :2].cpu()
            distances = (trajectory - ego[:, :, :2]).norm(dim=-1)
            if not torch.isfinite(distances).all():
                raise FloatingPointError("non-finite predicted or target trajectory")
        for index, name in enumerate(dataset.files[position : position + count]):
            stem = Path(name).stem
            city = stem.rsplit("_", 1)[0] if "_" in stem else "unlabeled"
            source = source_group(name)
            motion = "near_start" if ego[index, -1, :2].norm().item() < near_meters else "other"
            for key in (
                "all",
                f"city:{city}",
                f"city:{city}/endpoint:{motion}",
                f"source:{source}",
                f"source:{source}/endpoint:{motion}",
            ):
                totals[key][0] += 1
                totals[key][1] += distances[index].mean().item()
                totals[key][2] += distances[index, -1].item()
        position += count
    return {
        key: {"count": n, "ade_m": ade / n, "fde_m": fde / n}
        for key, (n, ade, fde) in sorted(totals.items())
    }


def main(argv=None):
    evaluator_identity = sha256(__file__)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--group", action="append", required=True, help="NAME=MANIFEST")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 123])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--near-meters", type=float, default=2.0)
    parser.add_argument("--ema", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.batch_size < 1
        or args.steps < 2
        or len(set(args.seeds)) != len(args.seeds)
        or not math.isfinite(args.temperature)
        or args.temperature < 0
        or not math.isfinite(args.near_meters)
        or args.near_meters <= 0
    ):
        parser.error("invalid batch size, solver steps, seeds, temperature or endpoint threshold")
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        groups = parse_groups(args.group)
    except ValueError as exc:
        parser.error(str(exc))
    config = PlannerConfig(**json.loads(args.config.read_text()))
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        parser.error("device must be CPU or an available CUDA device")
    datasets = {}
    group_info = {}
    for name, manifest in groups.items():
        datasets[name] = NuPlanDataset(
            args.data_dir,
            manifest,
            past_neighbors=config.agent_num,
            predicted_neighbors=config.predicted_neighbor_num,
        )
        group_info[name] = {
            "manifest": str(manifest),
            "samples": len(datasets[name]),
            "data_identity": dataset_identity(args.data_dir, manifest, {"split": "open_loop"}),
        }
    results = []
    for checkpoint in args.checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        weights = state.get("ema" if args.ema else "model")
        if weights is None:
            raise ValueError(f"checkpoint lacks requested weights: {checkpoint}")
        model = DiffusionPlanner(config).to(device).eval()
        model.load_state_dict(weights)
        trials = {
            name: {
                str(seed): score(
                    model,
                    dataset,
                    seed=seed,
                    device=device,
                    batch_size=args.batch_size,
                    steps=args.steps,
                    temperature=args.temperature,
                    near_meters=args.near_meters,
                )
                for seed in args.seeds
            }
            for name, dataset in datasets.items()
        }
        results.append(
            {
                "checkpoint": str(checkpoint),
                "sha256": sha256(checkpoint),
                "epoch": state.get("epoch"),
                "updates_in_epoch": (state.get("progress") or {}).get("updates"),
                "training_identity": state.get("identity"),
                "trials": trials,
            }
        )
    report = {
        "protocol": "fixed_noise_open_loop_not_official_nuplan",
        "evaluator_sha256": evaluator_identity,
        "note": "Endpoint proximity does not prove the vehicle stayed stationary. "
        "Noise and batches are fixed only within this protocol and configuration. "
        "Source labels are prepared-path digests; unknown can combine unrelated sources.",
        "device": str(device),
        "accelerator_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "config": asdict(config),
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "steps": args.steps,
        "temperature": args.temperature,
        "near_meters": args.near_meters,
        "weights": "ema" if args.ema else "model",
        "groups": group_info,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
