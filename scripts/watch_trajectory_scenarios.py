"""Render rolling closed-loop trajectory forecasts from retained checkpoints.

The sidecar watches epoch checkpoints so the already-running trainer does not need
to be restarted or have its checkpoint recipe identity changed. Scenario labels
are geometry-based selections from the validation manifest, not nuPlan annotations.
Each 100 ms update advances from the model's preceding prediction; the video is not
a ground-truth-corrected replay of observed nuPlan states.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.augmentation import to_ego_frame
from diffusion_planner.data import NuPlanDataset, normalize_observations
from diffusion_planner.sampling import sample_dpm_solver

SCENARIOS = ("lane_following", "turn", "lateral_shift")
COLORS = {
    "background": (37, 27, 20),
    "lane": (138, 119, 102),
    "route": (236, 158, 83),
    "target": (151, 218, 56),
    "prediction": (98, 103, 255),
    "origin": (252, 247, 243),
    "text": (249, 243, 238),
    "muted": (198, 181, 166),
    "grid": (70, 55, 43),
}
SAMPLE_RATE_HZ = 10


def _wrapped_angle(delta: float) -> float:
    return math.atan2(math.sin(delta), math.cos(delta))


def _score_scenario(category: str, dx: float, dy: float, yaw_delta: float, path: float):
    if category == "lane_following":
        eligible = dx > 20 and abs(dy) < 3 and abs(yaw_delta) < 0.2
        return eligible, dx - 8 * abs(dy) - 10 * abs(yaw_delta)
    if category == "turn":
        eligible = path > 15 and abs(yaw_delta) > 0.6
        return eligible, abs(yaw_delta)
    eligible = dx > 10 and abs(dy) > 3 and abs(yaw_delta) < 0.4
    return eligible, abs(dy) - 4 * abs(yaw_delta)


def select_scenarios(data_dir: Path, manifest: Path) -> list[dict]:
    """Choose one deterministic representative from each geometric category."""
    names = json.loads(manifest.read_text())
    candidates = {category: [] for category in SCENARIOS}
    root = data_dir.resolve()
    for name in names:
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("validation manifest path escapes data directory")
        with np.load(path, allow_pickle=False) as sample:
            future = sample["ego_agent_future"].astype(np.float64)
            xy = future[:, :2]
            yaw_delta = _wrapped_angle(float(future[-1, 2] - future[0, 2]))
            dx, dy = map(float, xy[-1])
            path_length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
            map_name = str(sample["map_name"].item())
            token = str(sample["token"].item())
        for category in SCENARIOS:
            eligible, score = _score_scenario(category, dx, dy, yaw_delta, path_length)
            if eligible:
                candidates[category].append(
                    {
                        "category": category,
                        "path": name,
                        "map_name": map_name,
                        "token": token,
                        "score": score,
                        "endpoint_dx_m": dx,
                        "endpoint_dy_m": dy,
                        "endpoint_yaw_change_rad": yaw_delta,
                        "expert_path_length_m": path_length,
                    }
                )
    by_map = {}
    for category in SCENARIOS:
        if not candidates[category]:
            raise ValueError(f"validation split has no eligible {category} diagnostic scene")
        maximum = max(item["score"] for item in candidates[category])
        by_map[category] = {}
        for item in candidates[category]:
            item["normalized_score"] = item["score"] / maximum if maximum else 0.0
            prior = by_map[category].get(item["map_name"])
            if prior is None or (item["score"], item["path"]) > (prior["score"], prior["path"]):
                by_map[category][item["map_name"]] = item

    combinations = []
    for lane in by_map["lane_following"].values():
        for turn in by_map["turn"].values():
            for shift in by_map["lateral_shift"].values():
                choices = (lane, turn, shift)
                if len({item["map_name"] for item in choices}) == len(SCENARIOS):
                    combinations.append(choices)
    if combinations:
        selected = max(
            combinations,
            key=lambda choices: (
                sum(item["normalized_score"] for item in choices),
                tuple(item["path"] for item in choices),
            ),
        )
    else:
        selected = tuple(
            max(by_map[category].values(), key=lambda item: (item["score"], item["path"]))
            for category in SCENARIOS
        )
    return [dict(item) for item in selected]


def _masked_lines(lanes: np.ndarray):
    for lane in lanes:
        valid = np.isfinite(lane[:, :2]).all(axis=-1) & (np.abs(lane[:, :8]).sum(axis=-1) > 1e-8)
        points = lane[valid, :2]
        if len(points) >= 2:
            yield points


def _draw_line(cv2, frame, points, color, width):
    if len(points) < 2:
        return
    pixels = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pixels], False, color, width, lineType=cv2.LINE_AA)


def advance_closed_loop_inputs(inputs: dict[str, torch.Tensor], decoded: torch.Tensor, dt: float):
    """Advance observations by one model-predicted step and reframe them at the new ego pose."""
    if dt <= 0 or decoded.ndim != 4 or decoded.shape[2] < 1 or decoded.shape[-1] != 4:
        raise ValueError("decoded trajectories and time step are incompatible")
    updated = {name: value.clone() for name, value in inputs.items()}
    ego = updated["ego_current_state"]
    next_ego = decoded[:, 0, 0]
    previous_yaw = torch.atan2(ego[:, 3], ego[:, 2])
    next_yaw = torch.atan2(next_ego[:, 3], next_ego[:, 2])
    delta_yaw = torch.atan2(torch.sin(next_yaw - previous_yaw), torch.cos(next_yaw - previous_yaw))
    velocity = (next_ego[:, :2] - ego[:, :2]) / dt
    acceleration = (velocity - ego[:, 4:6]) / dt
    speed = velocity.norm(dim=-1).clamp_min(1e-3)
    yaw_rate = delta_yaw / dt

    ego[:, :2] = next_ego[:, :2]
    ego[:, 2] = next_yaw.cos()
    ego[:, 3] = next_yaw.sin()
    ego[:, 4:6] = velocity
    ego[:, 6:8] = acceleration
    ego[:, 8] = torch.atan(3.089 * yaw_rate / speed)
    ego[:, 9] = yaw_rate

    agents = updated["neighbor_agents_past"]
    old_latest = agents[:, :, -1].clone()
    agents[:, :, :-1] = agents[:, :, 1:].clone()
    agents[:, :, -1] = old_latest
    predicted_neighbors = min(decoded.shape[1] - 1, agents.shape[1])
    for index in range(predicted_neighbors):
        previous = old_latest[:, index]
        current = decoded[:, index + 1, 0]
        valid = previous[:, :4].ne(0).any(dim=-1)
        next_agent = torch.zeros_like(previous)
        next_agent[:, :2] = current[:, :2]
        agent_yaw = torch.atan2(current[:, 3], current[:, 2])
        next_agent[:, 2] = agent_yaw.cos()
        next_agent[:, 3] = agent_yaw.sin()
        next_agent[:, 4:6] = (current[:, :2] - previous[:, :2]) / dt
        next_agent[:, 6:] = previous[:, 6:]
        next_agent[~valid] = 0
        agents[:, index, -1] = next_agent

    dummy_ego = ego.new_zeros((ego.shape[0], 1, 3))
    dummy_neighbors = ego.new_zeros((ego.shape[0], predicted_neighbors, 1, 3))
    reframed, _, _ = to_ego_frame(updated, dummy_ego, dummy_neighbors)
    return reframed


@torch.inference_mode()
def closed_loop_forecasts(
    model: DiffusionPlanner,
    inputs: dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    steps: int,
    temperature: float,
):
    """Run a new full-horizon forecast at each 100 ms model-generated state.

    The resulting 81 forecasts start at t=0, 0.1, ..., 8.0 seconds. Each next
    observation comes from the first point of the previous forecast, so this is an
    explicit closed-loop diagnostic without ground-truth corrections.
    """
    batch = inputs["ego_current_state"].shape[0]
    horizon = model.config.future_len
    generator = torch.Generator(device="cpu").manual_seed(seed)
    current_inputs = {name: value.to(device).clone() for name, value in inputs.items()}
    world_position = torch.zeros(batch, 2, device=device)
    world_yaw = torch.zeros(batch, device=device)
    history = [world_position.cpu().numpy().copy()]
    forecasts = []

    for timestamp in range(horizon + 1):
        normalized = normalize_observations(current_inputs)
        encoded, result = model(normalized)
        current = result["current_states"]
        noise = (
            torch.randn(
                batch,
                model.config.participant_num,
                horizon + 1,
                4,
                generator=generator,
            ).to(device)
            * temperature
        )
        sampled = sample_dpm_solver(model, encoded, normalized, current, noise, steps=steps)
        decoded = model.normalizer.inverse(sampled[:, :, 1:])

        cosine = world_yaw.cos()
        sine = world_yaw.sin()
        local_xy = decoded[:, 0, :, :2]
        forecast_world = torch.stack(
            (
                world_position[:, None, 0]
                + cosine[:, None] * local_xy[..., 0]
                - sine[:, None] * local_xy[..., 1],
                world_position[:, None, 1]
                + sine[:, None] * local_xy[..., 0]
                + cosine[:, None] * local_xy[..., 1],
            ),
            dim=-1,
        )
        forecasts.append(forecast_world.cpu().numpy())
        if timestamp == horizon:
            break

        next_ego = decoded[:, 0, 0]
        next_local = next_ego[:, :2]
        world_position = world_position + torch.stack(
            (
                cosine * next_local[:, 0] - sine * next_local[:, 1],
                sine * next_local[:, 0] + cosine * next_local[:, 1],
            ),
            dim=-1,
        )
        world_yaw = world_yaw + torch.atan2(next_ego[:, 3], next_ego[:, 2])
        history.append(world_position.cpu().numpy().copy())
        current_inputs = advance_closed_loop_inputs(current_inputs, decoded, 1 / SAMPLE_RATE_HZ)

    return np.stack(history, axis=1), np.stack(forecasts, axis=1)


def render_video(record: dict, output: Path, epoch: int, seed: int):
    """Animate successive eight-second forecasts from a model-driven rollout."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for trajectory video rendering") from exc
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for trajectory videos")

    width = height = 800
    plot = (48, 118, 752, 742)
    rollout = np.asarray(record["rollout"], dtype=np.float64)
    forecasts = np.asarray(record["forecasts"], dtype=np.float64)
    trajectory_points = np.concatenate((rollout, forecasts.reshape(-1, 2)), axis=0)
    low = trajectory_points.min(axis=0)
    high = trajectory_points.max(axis=0)
    extent = np.maximum(high - low, 1.0)
    low -= np.maximum(extent * 0.16, 12.0)
    high += np.maximum(extent * 0.16, 12.0)
    scale = min((plot[2] - plot[0]) / (high[0] - low[0]), (plot[3] - plot[1]) / (high[1] - low[1]))
    used = (high - low) * scale
    offset = np.array(
        [
            plot[0] + ((plot[2] - plot[0]) - used[0]) / 2 - low[0] * scale,
            plot[3] - ((plot[3] - plot[1]) - used[1]) / 2 + low[1] * scale,
        ]
    )

    def project(points):
        return np.rint(points * np.array([scale, -scale]) + offset).astype(int)

    lane_lines = list(_masked_lines(record["lanes"]))
    route_lines = list(_masked_lines(record["route_lanes"]))
    origin = tuple(project(np.array([[0.0, 0.0]]))[0])

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".partial.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(SAMPLE_RATE_HZ),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for step in range(len(forecasts)):
            frame = np.empty((height, width, 3), dtype=np.uint8)
            frame[:] = COLORS["background"]
            cv2.putText(
                frame,
                f"Diffusion Planner | {record['title']} | rolling forecasts",
                (48, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                COLORS["text"],
                2,
                cv2.LINE_AA,
            )
            horizon_seconds = len(forecasts[step]) / SAMPLE_RATE_HZ
            caption = (
                f"epoch {epoch:03d} | closed-loop t={step / SAMPLE_RATE_HZ:.1f}s | "
                f"{horizon_seconds:.1f}s forecast | update {step + 1}/{len(forecasts)}"
            )
            cv2.putText(
                frame,
                caption,
                (50, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLORS["muted"],
                1,
                cv2.LINE_AA,
            )
            for x in np.linspace(low[0], high[0], 7)[1:-1]:
                px = int(round(x * scale + offset[0]))
                cv2.line(frame, (px, plot[1]), (px, plot[3]), COLORS["grid"], 1)
            for y in np.linspace(low[1], high[1], 7)[1:-1]:
                py = int(round(-y * scale + offset[1]))
                cv2.line(frame, (plot[0], py), (plot[2], py), COLORS["grid"], 1)
            for lane in lane_lines:
                _draw_line(cv2, frame, project(lane[:, :2]), COLORS["lane"], 1)
            for lane in route_lines:
                _draw_line(cv2, frame, project(lane[:, :2]), COLORS["route"], 2)
            for prior in range(max(0, step - 7), step):
                path = np.concatenate((rollout[prior : prior + 1], forecasts[prior]), axis=0)
                _draw_line(cv2, frame, project(path), COLORS["muted"], 1)
            current_position = rollout[step]
            current_forecast = np.concatenate((current_position[None], forecasts[step]), axis=0)
            _draw_line(cv2, frame, project(rollout[: step + 1]), COLORS["target"], 3)
            _draw_line(cv2, frame, project(current_forecast), COLORS["prediction"], 3)
            current_pixel = tuple(project(current_position[None])[0])
            cv2.circle(frame, origin, 4, COLORS["origin"], -1, cv2.LINE_AA)
            cv2.circle(frame, current_pixel, 8, COLORS["target"], -1, cv2.LINE_AA)
            cv2.rectangle(frame, (48, 760), (752, 790), (29, 39, 52), -1)
            cv2.line(frame, (66, 775), (105, 775), COLORS["target"], 4, cv2.LINE_AA)
            cv2.putText(
                frame,
                "Model rollout",
                (114, 781),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                COLORS["muted"],
                1,
                cv2.LINE_AA,
            )
            cv2.line(frame, (290, 775), (329, 775), COLORS["prediction"], 4, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"Current re-prediction (seed {seed})",
                (338, 781),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                COLORS["muted"],
                1,
                cv2.LINE_AA,
            )
            process.stdin.write(frame[:, :, ::-1].tobytes())
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        status = process.wait()
        if status:
            raise RuntimeError(f"ffmpeg failed ({status}): {stderr.decode(errors='replace')}")
        temporary.replace(output)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)
        raise


def render_epoch(
    epoch_path: Path,
    dataset: NuPlanDataset,
    selected: list[dict],
    model: DiffusionPlanner,
    device: torch.device,
    seed: int,
    steps: int,
    temperature: float,
    output: Path,
):
    state = torch.load(epoch_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    samples = [dataset[dataset.files.index(item["path"])] for item in selected]
    inputs, _, _, _ = default_collate(samples)
    raw_lanes = inputs["lanes"].numpy()
    raw_routes = inputs["route_lanes"].numpy()
    rollout, forecasts = closed_loop_forecasts(model, inputs, device, seed, steps, temperature)
    records = []
    for index, selection in enumerate(selected):
        records.append(
            {
                "category": selection["category"],
                "title": selection["category"].replace("_", " ").title(),
                "path": selection["path"],
                "map_name": selection["map_name"],
                "token": selection["token"],
                "lanes": raw_lanes[index],
                "route_lanes": raw_routes[index],
                "rollout": rollout[index],
                "forecasts": forecasts[index],
            }
        )
    videos = []
    for record in records:
        path = output / f"{record['category']}.mp4"
        render_video(record, path, int(state["epoch"]), seed)
        videos.append(path)
    return int(state["epoch"]), videos


def atomic_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mlflow-uri", required=True)
    parser.add_argument("--run-id", required=True, help="source training run ID")
    parser.add_argument(
        "--artifact-run-id", help="destination run; defaults to the source's dashboard companion"
    )
    parser.add_argument("--device", default="cpu", choices=("cpu",))
    parser.add_argument("--sampling-seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--poll-seconds", type=float, default=20)
    parser.add_argument(
        "--idle-timeout-seconds",
        type=float,
        default=0,
        help="exit after this long without a checkpoint; 0 watches until the MLflow run ends",
    )
    parser.add_argument("--once", action="store_true", help="render one pending checkpoint")
    parser.add_argument("--start-epoch", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 2 or args.poll_seconds <= 0 or args.idle_timeout_seconds < 0:
        parser.error("steps and poll interval must be positive; idle timeout cannot be negative")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    config = PlannerConfig(**json.loads(args.config.read_text()))
    dataset = NuPlanDataset(
        args.data_dir,
        args.validation_manifest,
        past_neighbors=config.agent_num,
        predicted_neighbors=config.predicted_neighbor_num,
    )
    selected = select_scenarios(args.data_dir, args.validation_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = args.output_dir / "fixed_scenarios.json"
    if selected_path.exists():
        existing = json.loads(selected_path.read_text())
        if existing != selected:
            raise ValueError("fixed validation scene selection changed")
    else:
        atomic_json(selected_path, selected)

    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=args.mlflow_uri)
    source_run = client.get_run(args.run_id)
    artifact_run_id = args.artifact_run_id or source_run.data.tags.get("dashboard.clean_run_id")
    if artifact_run_id is None:
        parser.error(
            "source run has no metrics companion; start watch_training_dashboard.py first "
            "or pass --artifact-run-id explicitly"
        )
    client.get_run(artifact_run_id)
    model = DiffusionPlanner(config)
    processed_path = args.output_dir / "processed_epochs.json"
    processed = set(json.loads(processed_path.read_text())) if processed_path.exists() else set()
    last_checkpoint_seen = time.monotonic()

    while True:
        pending = []
        for checkpoint in sorted((args.checkpoint_dir / "epochs").glob("epoch-*.pt")):
            match = re.fullmatch(r"epoch-(\d{6})", checkpoint.stem)
            if match is None:
                continue
            epoch = int(match.group(1))
            if epoch >= args.start_epoch and epoch not in processed:
                pending.append((epoch, checkpoint))
        if pending:
            last_checkpoint_seen = time.monotonic()
            epoch, checkpoint = pending[0]
            destination = args.output_dir / f"epoch-{epoch:06d}"
            rendered_epoch, videos = render_epoch(
                checkpoint,
                dataset,
                selected,
                model,
                torch.device(args.device),
                args.sampling_seed,
                args.steps,
                args.temperature,
                destination,
            )
            artifact_path = f"epoch-{rendered_epoch:06d}"
            for video in videos:
                client.log_artifact(
                    artifact_run_id,
                    str(video),
                    artifact_path=f"trajectory_scenarios/{artifact_path}",
                )
            processed.add(epoch)
            atomic_json(processed_path, sorted(processed))
            print(f"rendered epoch {epoch}: {', '.join(str(path) for path in videos)}", flush=True)
            print(f"uploaded videos to MLflow run {artifact_run_id}", flush=True)
            if args.once:
                return
            continue

        run = client.get_run(args.run_id)
        if run.info.status != "RUNNING":
            print(f"run status is {run.info.status}; no more pending checkpoints", flush=True)
            return
        if args.idle_timeout_seconds and (
            time.monotonic() - last_checkpoint_seen > args.idle_timeout_seconds
        ):
            print("no new retained epoch checkpoint before idle timeout", flush=True)
            return
        if args.once:
            print("no pending checkpoint", flush=True)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
