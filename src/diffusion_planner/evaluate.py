"""Compute diagnostic ego displacement on preprocessed data, not nuPlan scores."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.checkpoint_import import import_official_state
from diffusion_planner.data import NuPlanDataset, normalize_observations
from diffusion_planner.guidance import make_collision_score
from diffusion_planner.metrics import displacement_errors
from diffusion_planner.sampling import sample_dpm_solver


def open_loop_metrics(
    model,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    seeds: list[int],
    steps: int = 10,
    temperature: float = 0.5,
    near_meters: float = 2.0,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Compute fixed-noise open-loop ego displacement metrics by seed and group.

    This is a diagnostic on prepared trajectories, not a nuPlan closed-loop score.
    It does not advance the model's training RNG and restores its prior mode.
    """
    if (
        batch_size < 1
        or steps < 2
        or not seeds
        or len(set(seeds)) != len(seeds)
        or not math.isfinite(temperature)
        or temperature < 0
        or not math.isfinite(near_meters)
        or near_meters <= 0
    ):
        raise ValueError("invalid open-loop batch size, steps, seeds, temperature or threshold")
    unavailable_cuda = device.type == "cuda" and not torch.cuda.is_available()
    if device.type not in ("cpu", "cuda") or unavailable_cuda:
        raise ValueError("open-loop evaluation requires an available CPU or CUDA device")

    def groups_for(name: str, target: torch.Tensor) -> tuple[str, ...]:
        stem = Path(name).stem
        city = stem.rsplit("_", 1)[0] if "_" in stem else "unlabeled"
        parts = Path(name).parts
        source = "unknown"
        if (
            len(parts) >= 4
            and parts[-4] == "shards"
            and parts[-3] in {"train", "validation"}
            and re.fullmatch(r"[0-9a-f]{64}", parts[-2])
        ):
            source = parts[-2]
        elif len(parts) >= 3 and parts[-3] == "shards" and re.fullmatch(r"[0-9a-f]{64}", parts[-2]):
            source = parts[-2]
        motion = "near_start" if target[-1, :2].norm().item() < near_meters else "other"
        return (
            "all",
            f"city:{city}",
            f"city:{city}/endpoint:{motion}",
            f"source:{source}",
            f"source:{source}/endpoint:{motion}",
        )

    was_training = model.training
    model.eval()
    result: dict[str, dict[str, dict[str, float | int]]] = {}
    try:
        with torch.no_grad():
            for seed in seeds:
                noise_generator = torch.Generator(device="cpu").manual_seed(seed)
                loader_generator = torch.Generator(device="cpu").manual_seed(seed)
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0,
                    generator=loader_generator,
                )
                totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
                position = 0
                for inputs, ego, _, _ in loader:
                    count = ego.size(0)
                    noise = (
                        torch.randn(
                            count,
                            model.config.participant_num,
                            model.config.future_len + 1,
                            4,
                            generator=noise_generator,
                        )
                        * temperature
                    )
                    inputs = normalize_observations(
                        {name: value.to(device) for name, value in inputs.items()}
                    )
                    encoded, output = model(inputs)
                    sampled = sample_dpm_solver(
                        model,
                        encoded,
                        inputs,
                        output["current_states"],
                        noise.to(device),
                        steps=steps,
                    )
                    predicted = model.normalizer.inverse(sampled[:, :, 1:])[:, 0, :, :2].cpu()
                    target = ego[:, :, :2]
                    distances = torch.linalg.vector_norm(predicted - target, dim=-1)
                    if not torch.isfinite(distances).all():
                        raise FloatingPointError("non-finite open-loop prediction or target")
                    ade = distances.mean(dim=-1)
                    fde = distances[:, -1]
                    for index, name in enumerate(dataset.files[position : position + count]):
                        for group in groups_for(name, ego[index]):
                            totals[group][0] += 1
                            totals[group][1] += ade[index].item()
                            totals[group][2] += fde[index].item()
                    position += count
                if position != len(dataset):
                    raise RuntimeError("open-loop loader did not visit every manifest sample")
                result[str(seed)] = {
                    group: {
                        "count": int(values[0]),
                        "ade_m": values[1] / values[0],
                        "fde_m": values[2] / values[0],
                    }
                    for group, values in sorted(totals.items())
                }
    finally:
        model.train(was_training)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True, help="trusted training checkpoint")
    parser.add_argument("--config", help="JSON PlannerConfig overrides used by checkpoint")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--ema", action="store_true", help="evaluate EMA weights")
    parser.add_argument(
        "--official-checkpoint", action="store_true", help="map upstream checkpoint keys"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--collision-guidance", action="store_true")
    parser.add_argument("--guidance-scale", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.temperature < 0 or args.guidance_scale < 0:
        parser.error("temperature and guidance scale must be nonnegative")
    config = PlannerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    dataset = NuPlanDataset(
        args.data_dir,
        args.manifest,
        past_neighbors=config.agent_num,
        predicted_neighbors=config.predicted_neighbor_num,
    )
    model = DiffusionPlanner(config).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ema_key = "ema_state_dict" if args.official_checkpoint else "ema"
    if args.ema and state.get(ema_key) is None:
        raise ValueError("checkpoint does not contain EMA weights")
    weights = state[ema_key] if args.ema else state.get("model", state)
    if args.official_checkpoint:
        import_official_state(model, weights)
    else:
        model.load_state_dict(weights)
    torch.manual_seed(args.seed)
    ades, fdes = [], []
    for inputs, ego, _, _ in DataLoader(dataset, batch_size=1, shuffle=False):
        dimensions = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :][
            ..., [7, 6]
        ]
        inputs = normalize_observations(inputs)
        with torch.no_grad():
            encoded, output = model(inputs)
            current = output["current_states"]
            noise = (
                torch.randn(1, config.participant_num, config.future_len + 1, 4) * args.temperature
            )
            score = (
                make_collision_score(model.normalizer, dimensions, output["neighbor_current_mask"])
                if args.collision_guidance
                else None
            )
            normalized = sample_dpm_solver(
                model,
                encoded,
                inputs,
                current,
                noise,
                steps=args.steps,
                score_fn=score,
                score_scale=args.guidance_scale if score else 0.0,
            )
            trajectory = model.normalizer.inverse(normalized[:, :, 1:])[:, 0]
            valid = torch.ones(ego.shape[:-1], dtype=torch.bool)
            ade, fde = displacement_errors(trajectory, ego, valid)
            ades.append(ade.item())
            fdes.append(fde.item())
    print(
        json.dumps(
            {
                "protocol": "diagnostic_ego_open_loop",
                "samples": len(ades),
                "seed": args.seed,
                "temperature": args.temperature,
                "collision_guidance": args.collision_guidance,
                "guidance_scale": args.guidance_scale if args.collision_guidance else 0.0,
                "weights": "ema" if args.ema else "model",
                "official_checkpoint": args.official_checkpoint,
                "steps": args.steps,
                "ego_ade_m": sum(ades) / len(ades),
                "ego_fde_m": sum(fdes) / len(fdes),
            }
        )
    )


if __name__ == "__main__":
    main()
