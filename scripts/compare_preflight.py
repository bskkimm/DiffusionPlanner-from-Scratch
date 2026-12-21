"""Compare trusted checkpoints with identical held-out diffusion draws.

This is an open-loop loss diagnostic, not an official driving evaluation.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.data import NuPlanDataset
from diffusion_planner.training import dataset_identity, validate


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    evaluator_identity = sha256(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 123])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("batch size must be positive and seeds unique")
    if args.output.exists():
        raise FileExistsError(args.output)
    config = PlannerConfig(**json.loads(args.config.read_text()))
    dataset = NuPlanDataset(
        args.data_dir,
        args.manifest,
        past_neighbors=config.agent_num,
        predicted_neighbors=config.predicted_neighbor_num,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device(args.device)
    identity = dataset_identity(args.data_dir, args.manifest, {"split": "validation"})
    results = []
    for path in args.checkpoint:
        # Checkpoints are pickle-based and must be trusted by the caller.
        state = torch.load(path, map_location="cpu", weights_only=False)
        weights = state.get("ema" if args.ema else "model")
        if weights is None:
            raise ValueError(f"checkpoint lacks requested weights: {path}")
        model = DiffusionPlanner(config).to(device)
        model.load_state_dict(weights)
        trials = [validate(model, loader, device=device, seed=seed) for seed in args.seeds]
        results.append(
            {
                "checkpoint": str(path),
                "sha256": sha256(path),
                "epoch": state.get("epoch"),
                "trials": [
                    {"seed": seed, **trial} for seed, trial in zip(args.seeds, trials, strict=True)
                ],
                "mean_loss": sum(x["loss"] for x in trials) / len(trials),
            }
        )
    report = {
        "kind": "held_out_diffusion_loss_diagnostic",
        "evaluator_sha256": evaluator_identity,
        "dataset_identity": identity,
        "samples": len(dataset),
        "model": asdict(config),
        "batch_size": args.batch_size,
        "device": str(device),
        "torch": str(torch.__version__),
        "weights": "ema" if args.ema else "model",
        "note": "Fixed draws allow a controlled comparison; loss is not a nuPlan driving score.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
