"""Prepare a bounded single-log pilot using pinned external feature extraction.

Run with the external PlanTF and nuPlan SDK on PYTHONPATH. This pilot does not
certify split membership, full-pool completeness, or production readiness.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

UPSTREAM_REV = "a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df"


def validate_sample(path):
    """Reject incomplete or malformed released-configuration pilot samples."""
    shapes = {
        "ego_current_state": (10,),
        "ego_agent_future": (80, 3),
        "neighbor_agents_past": (32, 21, 11),
        "neighbor_agents_future": (32, 80, 3),
        "static_objects": (5, 10),
        "lanes": (70, 20, 12),
        "lanes_speed_limit": (70, 1),
        "lanes_has_speed_limit": (70, 1),
        "route_lanes": (25, 20, 12),
    }
    with np.load(path, allow_pickle=False) as sample:
        for key, shape in shapes.items():
            if key not in sample:
                raise ValueError(f"missing {key} in {path.name}")
            value = sample[key]
            if (
                value.shape != shape
                or value.dtype.kind not in "fbiu"
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid {key} in {path.name}: shape={value.shape}")


def validate_completion(files, received, failures, max_failed_fraction):
    """Allow a bounded number of recorded scene failures without partial outputs."""
    if not received and not files and not failures:
        return
    if (
        not files
        or len(files) != len(received) - len(failures)
        or len(failures) / max(len(received), 1) > max_failed_fraction
    ):
        raise RuntimeError("pilot incomplete; inspect pilot-report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--max-scene-failed-fraction", type=float, default=0.05)
    parser.add_argument("--original-db", type=Path, help="compare against the original source log")
    args = parser.parse_args()
    if args.count < 1 or args.count > 1000:
        parser.error("count must be between 1 and 1000")
    if not 0 <= args.max_scene_failed_fraction <= 1:
        parser.error("maximum failed scene fraction must be between zero and one")
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REV:
        raise ValueError(f"upstream revision must be {UPSTREAM_REV}")
    if subprocess.check_output(
        ["git", "-C", str(args.upstream), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("upstream checkout must be clean")
    args.output.mkdir(parents=True, exist_ok=False)
    # The upstream package has the same import name as this project; keeping it
    # first here deliberately isolates its feature extractor in this process.
    sys.path.insert(0, str(args.upstream.resolve()))
    import pyarrow.parquet as pq
    from diffusion_planner.data_process.data_processor import DataProcessor
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import (
        NuPlanScenarioBuilder,
    )
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential
    from plantf.data.compact_nuplan import restore_compact

    source = json.loads((args.archive / "manifest.json").read_text())
    name = source["source_name"]
    if Path(name).name != name or not name.endswith(".db"):
        raise ValueError("invalid source name")
    cfg = SimpleNamespace(
        save_path=str(args.output.resolve()),
        agent_num=32,
        static_objects_num=5,
        lane_num=70,
        lane_len=20,
        route_num=25,
        route_len=20,
    )
    anchors = pq.read_table(args.archive / "anchors.parquet", columns=["token"])
    tokens = anchors.column("token").to_pylist()
    if len(tokens) < 101:
        raise ValueError("log is too short for pilot anchor selection")
    # Avoid the first/last 20 seconds of each 5 Hz log, and spread the pilot.
    interior = tokens[100:-100]
    if not interior:
        raise ValueError("no interior anchors")
    positions = np.linspace(0, len(interior) - 1, min(args.count, len(interior)), dtype=int)
    chosen = [interior[i].hex() for i in positions]
    with tempfile.TemporaryDirectory(prefix="dp-compact-") as temp:
        if args.original_db:
            with args.original_db.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != source["source_sha256"] or args.original_db.name != name:
                raise ValueError("original source does not match archive")
            db = args.original_db.resolve()
        else:
            db = Path(temp) / name
            restore_compact(args.archive, db)
        builder = NuPlanScenarioBuilder(
            data_root=temp,
            map_root=str(args.maps.resolve()),
            sensor_root=None,
            db_files=[str(db)],
            map_version="nuplan-maps-v1.0",
        )
        filters = ScenarioFilter(
            scenario_types=None,
            scenario_tokens=chosen,
            log_names=None,
            map_names=None,
            num_scenarios_per_type=None,
            limit_total_scenarios=None,
            timestamp_threshold_s=None,
            ego_displacement_minimum_m=None,
            expand_scenarios=True,
            remove_invalid_goals=False,
            shuffle=False,
        )
        scenarios = builder.get_scenarios(filters, Sequential())
        received = [s.token for s in scenarios]
        if len(set(received)) != len(received) or not set(received) <= set(chosen):
            raise ValueError("unexpected or duplicate SDK scenarios")
        processor = DataProcessor(cfg)
        failures = []
        for scenario in scenarios:
            previous = set(args.output.glob("*.npz"))
            try:
                processor.work([scenario])
            except Exception as exc:
                for partial in set(args.output.glob("*.npz")) - previous:
                    partial.unlink()
                failures.append({"token": scenario.token, "error": repr(exc)})
    files = sorted(args.output.glob("*.npz"))
    for path in files:
        validate_sample(path)
    report = {
        "kind": "bounded_single_log_pilot",
        "source_sha256": source["source_sha256"],
        "source_mode": "original" if args.original_db else "restored",
        "upstream_commit": revision,
        "chosen_tokens": chosen,
        "returned_tokens": received,
        "sdk_rejected_tokens": sorted(set(chosen) - set(received)),
        "sdk_empty": not received,
        "samples": len(files),
        "failures": failures,
        "max_scene_failed_fraction": args.max_scene_failed_fraction,
        "note": "Pilot only; split identity, full data and parity are not certified.",
    }
    (args.output / "pilot-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    validate_completion(files, received, failures, args.max_scene_failed_fraction)
    (args.output / "manifest.json").write_text(json.dumps([p.name for p in files], indent=2) + "\n")


if __name__ == "__main__":
    main()
