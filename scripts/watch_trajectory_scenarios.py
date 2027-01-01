"""Render fixed validation-scene trajectory videos from retained checkpoints.

The sidecar watches epoch checkpoints so the already-running trainer does not need
to be restarted or have its checkpoint recipe identity changed. Scenario labels
are geometry-based selections from the validation manifest, not nuPlan annotations.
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


def render_video(record: dict, output: Path, epoch: int, seed: int):
    """Animate one fixed 8-second DP scene and write an MP4 via FFmpeg."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for trajectory video rendering") from exc
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for trajectory videos")

    width = height = 800
    plot = (48, 118, 752, 742)
    target = np.asarray(record["target"], dtype=np.float64)
    prediction = np.asarray(record["prediction"], dtype=np.float64)
    trajectory_points = np.concatenate((target, prediction), axis=0)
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
    target_pixels, prediction_pixels = project(target), project(prediction)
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
        for step in range(len(target)):
            frame = np.empty((height, width, 3), dtype=np.uint8)
            frame[:] = COLORS["background"]
            cv2.putText(
                frame,
                f"Diffusion Planner | {record['title']}",
                (48, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                COLORS["text"],
                2,
                cv2.LINE_AA,
            )
            horizon_seconds = len(target) / SAMPLE_RATE_HZ
            caption = (
                f"epoch {epoch:03d} | {record['map_name']} | "
                f"{(step + 1) / SAMPLE_RATE_HZ:.1f}s / {horizon_seconds:.1f}s"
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
            cv2.polylines(
                frame, [target_pixels.reshape(-1, 1, 2)], False, COLORS["target"], 2, cv2.LINE_AA
            )
            cv2.polylines(
                frame,
                [prediction_pixels.reshape(-1, 1, 2)],
                False,
                COLORS["prediction"],
                2,
                cv2.LINE_AA,
            )
            cv2.circle(frame, origin, 6, COLORS["origin"], -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(target_pixels[step]), 8, COLORS["target"], -1, cv2.LINE_AA)
            cv2.circle(
                frame, tuple(prediction_pixels[step]), 8, COLORS["prediction"], -1, cv2.LINE_AA
            )
            cv2.rectangle(frame, (48, 760), (752, 790), (29, 39, 52), -1)
            cv2.line(frame, (66, 775), (105, 775), COLORS["target"], 4, cv2.LINE_AA)
            cv2.putText(
                frame,
                "Recorded future",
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
                f"Model plan (seed {seed})",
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
    inputs, ego, _, _ = default_collate(samples)
    raw_lanes = inputs["lanes"].numpy()
    raw_routes = inputs["route_lanes"].numpy()
    inputs = normalize_observations({name: value.to(device) for name, value in inputs.items()})
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = (
        torch.randn(
            len(selected),
            model.config.participant_num,
            model.config.future_len + 1,
            4,
            generator=generator,
        )
        * temperature
    )
    with torch.inference_mode():
        encoded, result = model(inputs)
        sampled = sample_dpm_solver(
            model, encoded, inputs, result["current_states"], noise.to(device), steps=steps
        )
        predicted = model.normalizer.inverse(sampled[:, :, 1:])[:, 0, :, :2].cpu().numpy()
    targets = ego[:, :, :2].numpy()
    records = []
    for index, selection in enumerate(selected):
        distances = np.linalg.norm(predicted[index] - targets[index], axis=-1)
        records.append(
            {
                "category": selection["category"],
                "title": selection["category"].replace("_", " ").title(),
                "path": selection["path"],
                "map_name": selection["map_name"],
                "token": selection["token"],
                "lanes": raw_lanes[index],
                "route_lanes": raw_routes[index],
                "target": targets[index],
                "prediction": predicted[index],
                "ade_m": float(distances.mean()),
                "fde_m": float(distances[-1]),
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
