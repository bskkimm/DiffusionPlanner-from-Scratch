"""Build bounded, resumable Diffusion Planner shards from shared compact logs.

This coordinator invokes prepare_compact_pilot.py in separate processes. A job
is published only after both requested sample counts have been met. It is not a
claim of benchmark reproduction or representative scenario-type sampling.
"""

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

UPSTREAM_REV = "a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df"
REUSABLE_PILOT_SHA256 = "fe7fbb7a4787abd1b083f7ff922be079c0cfba50a36fd2c57359e94dc5e7dc5c"
REUSABLE_COORDINATOR_SHA256 = "0238e4ca7f3d6fd7a2ff51a93019962e8fb477953261f039e99fd7668d37780d"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    fd, temporary = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def inventory(pool, splitter):
    """Check receipt identities, unique logs, and official train/val membership."""
    splits = yaml.safe_load(splitter.read_text())["log_splits"]
    known = {name: set(splits[name]) for name in ("train", "val")}
    if known["train"] & known["val"]:
        raise ValueError("official splitter has overlapping log names")
    result = {"train": [], "validation": []}
    names, identities = set(), set()
    for path in sorted((pool / "receipts").glob("*.json")):
        receipt = json.loads(path.read_text())
        split = receipt.get("split")
        source = receipt.get("source", "")
        identity = receipt.get("sha256", "")
        if split not in result or receipt.get("status") != "converted":
            raise ValueError(f"invalid receipt: {path}")
        if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError(f"invalid source digest: {path}")
        name = Path(source).stem
        if name in names or identity in identities:
            raise ValueError(f"duplicate source: {name}")
        names.add(name)
        identities.add(identity)
        if name not in known["train" if split == "train" else "val"]:
            raise ValueError(f"source {name} does not belong to {split}")
        manifest = pool / identity / "manifest.json"
        stored = json.loads(manifest.read_text())
        if (
            stored.get("source_sha256") != identity
            or stored.get("source_name") != Path(source).name
        ):
            raise ValueError(f"archive identity mismatch: {identity}")
        result[split].append(identity)
    if not all(result.values()):
        raise ValueError("both training and validation receipts are required")
    return result


def partition_sources(sources, partitions, index):
    """Deterministically partition each split without sharing source logs."""
    if partitions < 1 or not 0 <= index < partitions:
        raise ValueError("invalid source partition")
    selected = {split: values[index::partitions] for split, values in sources.items()}
    if not all(selected.values()):
        raise ValueError("partition has no training or validation sources")
    return selected


def staging_environment(directory):
    """Confine child temporary files to the per-log directory cleaned by parent."""
    env = os.environ.copy()
    env["TMPDIR"] = str(directory)
    return env


def checked_shard(path, source, split):
    receipt = json.loads((path / "shard-receipt.json").read_text())
    if receipt["source"] != source or receipt["split"] != split:
        raise ValueError(f"shard identity mismatch: {path}")
    if digest(path / "pilot-report.json") != receipt["report_sha256"]:
        raise ValueError(f"shard report changed: {path}")
    for name, expected in receipt["files"].items():
        if Path(name).name != name or digest(path / name) != expected:
            raise ValueError(f"shard file changed: {path / name}")
    return [f"shards/{split}/{source}/{name}" for name in receipt["files"]]


def verify_publication(output, ready, state, sources):
    """Recheck the fixed manifests and every referenced shard before reuse."""
    if ready["job_sha256"] != digest(state):
        raise ValueError("published job identity changed")
    for split in ("train", "validation"):
        manifest = output / f"{split}.json"
        if digest(manifest) != ready["manifest_sha256"][split]:
            raise ValueError(f"published {split} manifest changed")
        names = json.loads(manifest.read_text())
        if len(names) != ready[split] or len(set(names)) != len(names):
            raise ValueError(f"invalid published {split} manifest")
        checked = {}
        for name in names:
            parts = Path(name).parts
            if len(parts) != 4 or parts[:2] != ("shards", split) or parts[2] not in sources[split]:
                raise ValueError(f"invalid published sample path: {name}")
            if parts[2] not in checked:
                checked[parts[2]] = set(checked_shard(output.joinpath(*parts[:3]), parts[2], split))
            if name not in checked[parts[2]]:
                raise ValueError(f"published sample missing from receipt: {name}")


def reuse_verified_shards(old, output, job):
    """Copy complete shards from the pinned pre-SDK-empty-classification job."""
    if digest(old / "job.json") != job["reuse_job_sha256"]:
        raise ValueError("reuse source job identity changed")
    prior = json.loads((old / "job.json").read_text())
    if (
        prior.get("pilot_sha256") != REUSABLE_PILOT_SHA256
        or prior.get("coordinator_sha256") != REUSABLE_COORDINATOR_SHA256
    ):
        raise ValueError("reuse source was not produced by the approved previous version")
    ignored = {"pilot_sha256", "coordinator_sha256", "reuse_from", "reuse_job_sha256"}
    if {k: v for k, v in prior.items() if k not in ignored} != {
        k: v for k, v in job.items() if k not in ignored
    }:
        raise ValueError("reuse source recipe or environment differs")
    for split in ("train", "validation"):
        for receipt in sorted((old / "shards" / split).glob("*/shard-receipt.json")):
            source = receipt.parent.name
            if source not in job["sources"][split]:
                raise ValueError(f"unexpected source in reuse job: {source}")
            checked_shard(receipt.parent, source, split)
            destination = output / "shards" / split / source
            if destination.exists():
                checked_shard(destination, source, split)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".reuse-", dir=destination.parent) as temp:
                copy = Path(temp) / "shard"
                shutil.copytree(receipt.parent, copy)
                checked_shard(copy, source, split)
                os.replace(copy, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "maps", "upstream", "splitter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-goal", type=int, required=True)
    parser.add_argument("--validation-goal", type=int, required=True)
    parser.add_argument("--per-log", type=int, default=100)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--reuse-from", type=Path, help="verified partial job from prior version")
    parser.add_argument("--reserve-gib", type=float, default=30)
    parser.add_argument("--max-log-seconds", type=float, default=1800)
    parser.add_argument("--max-failed-fraction", type=float, default=0.05)
    parser.add_argument("--max-scene-failed-fraction", type=float, default=0.05)
    args = parser.parse_args()
    if min(args.train_goal, args.validation_goal, args.per_log) < 1 or args.per_log > 1000:
        parser.error("sample goals must be positive and per-log must be at most 1000")
    if args.reserve_gib < 0:
        parser.error("reserve must be nonnegative")
    if not 0 < args.max_log_seconds < float("inf"):
        parser.error("maximum log duration must be finite and positive")
    if not 0 <= args.max_failed_fraction <= 1:
        parser.error("maximum failed fraction must be between zero and one")
    if not 0 <= args.max_scene_failed_fraction <= 1:
        parser.error("maximum failed scene fraction must be between zero and one")
    args.pool, args.maps, args.upstream, args.splitter, args.output = (
        x.resolve() for x in (args.pool, args.maps, args.upstream, args.splitter, args.output)
    )
    if args.reuse_from:
        args.reuse_from = args.reuse_from.resolve()
        if args.output == args.reuse_from or args.output.is_relative_to(args.reuse_from):
            raise ValueError("reuse destination must be outside the source job")
    if any(
        args.output == p or args.output.is_relative_to(p)
        for p in (args.pool, args.maps, args.upstream)
    ):
        raise ValueError("output must be outside source directories")
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(args.upstream), "status", "--porcelain"], text=True
    ).strip()
    if revision != UPSTREAM_REV or dirty:
        raise ValueError("upstream checkout must be clean at the pinned revision")
    sources = partition_sources(
        inventory(args.pool, args.splitter), args.partitions, args.partition_index
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        maps = {
            str(p.relative_to(args.maps)): digest(p) for p in sorted(args.maps.glob("*/*/map.gpkg"))
        }
        maps["nuplan-maps-v1.0.json"] = digest(args.maps / "nuplan-maps-v1.0.json")
        if len(maps) < 2:
            raise ValueError("no map databases found")
        pilot = Path(__file__).with_name("prepare_compact_pilot.py")
        plantf = importlib.util.find_spec("plantf")
        nuplan = importlib.util.find_spec("nuplan")
        if plantf is None or nuplan is None or plantf.origin is None:
            raise RuntimeError("external PlanTF and nuPlan SDK must be on PYTHONPATH")
        plantf_root = Path(plantf.origin).parent
        sdk_root = Path(next(iter(nuplan.submodule_search_locations)))
        sdk_hash = hashlib.sha256()
        for path in sorted(sdk_root.rglob("*.py")):
            sdk_hash.update(str(path.relative_to(sdk_root)).encode())
            sdk_hash.update(bytes.fromhex(digest(path)))
        versions = {}
        for package in (
            "numpy",
            "torch",
            "pyarrow",
            "PyYAML",
            "shapely",
            "geopandas",
            "pandas",
            "scipy",
            "SQLAlchemy",
            "hydra-core",
            "tqdm",
        ):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        job = {
            "version": 1,
            "pool": str(args.pool),
            "upstream": str(args.upstream),
            "upstream_commit": revision,
            "maps": maps,
            "splitter": str(args.splitter),
            "splitter_sha256": digest(args.splitter),
            "pilot_sha256": digest(pilot),
            "coordinator_sha256": digest(Path(__file__)),
            "compact_reader_sha256": digest(plantf_root / "data/compact_nuplan.py"),
            "shared_reader_sha256": digest(plantf_root / "data/shared_nuplan.py"),
            "sdk_source_sha256": sdk_hash.hexdigest(),
            "packages": versions,
            "sources": sources,
            "train_goal": args.train_goal,
            "validation_goal": args.validation_goal,
            "per_log": args.per_log,
            "max_log_seconds": args.max_log_seconds,
            "partitions": args.partitions,
            "partition_index": args.partition_index,
            "max_failed_fraction": args.max_failed_fraction,
            "max_scene_failed_fraction": args.max_scene_failed_fraction,
            "python": sys.version,
            "reuse_from": str(args.reuse_from) if args.reuse_from else None,
            "reuse_job_sha256": digest(args.reuse_from / "job.json") if args.reuse_from else None,
        }
        state = output / "job.json"
        if state.exists() and json.loads(state.read_text()) != job:
            raise ValueError("job recipe changed; use a new output directory")
        if not state.exists():
            if any(p.name != ".lock" for p in output.iterdir()):
                raise ValueError("new output directory must be empty")
            atomic_json(state, job)
        ready_path = output / "DATASET_READY.json"
        if ready_path.exists():
            verify_publication(output, json.loads(ready_path.read_text()), state, sources)
            print("Published dataset verified; manifests remain unchanged.")
            return
        if args.reuse_from:
            reuse_verified_shards(args.reuse_from, output, job)
        results = {}
        skipped = {}
        sdk_empty = {}
        for split, goal in (("train", args.train_goal), ("validation", args.validation_goal)):
            destination = output / "shards" / split
            destination.mkdir(parents=True, exist_ok=True)
            filenames = []
            skipped[split] = []
            sdk_empty[split] = []
            attempted = 0
            for source in sources[split]:
                attempted += 1
                shard = destination / source
                if shard.exists():
                    filenames.extend(checked_shard(shard, source, split))
                    previous_report = json.loads((shard / "pilot-report.json").read_text())
                    if previous_report.get("sdk_empty"):
                        sdk_empty[split].append(source)
                else:
                    free = shutil.disk_usage(output).free
                    if free < args.reserve_gib * 1024**3:
                        raise RuntimeError(f"disk reserve reached before {source}")
                    with tempfile.TemporaryDirectory(prefix=".stage-", dir=destination) as temp:
                        prepared = Path(temp) / "prepared"
                        command = [
                            sys.executable,
                            str(pilot),
                            "--archive",
                            str(args.pool / source),
                            "--maps",
                            str(args.maps),
                            "--upstream",
                            str(args.upstream),
                            "--output",
                            str(prepared),
                            "--count",
                            str(args.per_log),
                            "--max-scene-failed-fraction",
                            str(args.max_scene_failed_fraction),
                        ]
                        try:
                            process = subprocess.run(
                                command,
                                capture_output=True,
                                text=True,
                                timeout=args.max_log_seconds,
                                env=staging_environment(temp),
                            )
                        except subprocess.TimeoutExpired as exc:
                            failures = output / "failures"
                            failures.mkdir(exist_ok=True)
                            (failures / f"{source}.log").write_text(str(exc) + "\n")
                            skipped[split].append(source)
                            print(f"Timed out {split} log {source}; see failures", flush=True)
                            continue
                        if process.returncode:
                            failures = output / "failures"
                            failures.mkdir(exist_ok=True)
                            (failures / f"{source}.log").write_text(process.stdout + process.stderr)
                            skipped[split].append(source)
                            print(f"Skipped failed {split} log {source}; see failures", flush=True)
                            continue
                        names = json.loads((prepared / "manifest.json").read_text())
                        extraction_report = json.loads((prepared / "pilot-report.json").read_text())
                        if extraction_report.get("sdk_empty"):
                            sdk_empty[split].append(source)
                        receipt = {
                            "source": source,
                            "split": split,
                            "files": {n: digest(prepared / n) for n in names},
                            "report_sha256": digest(prepared / "pilot-report.json"),
                        }
                        atomic_json(prepared / "shard-receipt.json", receipt)
                        os.replace(prepared, shard)
                        filenames.extend(checked_shard(shard, source, split))
                print(f"{split}: {len(filenames)}/{goal} samples", flush=True)
                if len(filenames) >= goal:
                    break
            if len(filenames) < goal:
                raise RuntimeError(f"{split} goal not met: {len(filenames)}/{goal}")
            eligible_attempts = attempted - len(sdk_empty[split])
            if len(skipped[split]) / max(eligible_attempts, 1) > args.max_failed_fraction:
                raise RuntimeError(
                    f"{split} failed-log fraction {len(skipped[split])}/{eligible_attempts} "
                    "exceeds limit"
                )
            results[split] = filenames[:goal]
        atomic_json(output / "train.json", results["train"])
        atomic_json(output / "validation.json", results["validation"])
        atomic_json(
            output / "DATASET_READY.json",
            {
                "train": len(results["train"]),
                "validation": len(results["validation"]),
                "job_sha256": digest(state),
                "manifest_sha256": {split: digest(output / f"{split}.json") for split in results},
                "skipped_logs": skipped,
                "sdk_empty_logs": sdk_empty,
            },
        )
        print("Dataset preparation complete; training preflight is a separate gate.")


if __name__ == "__main__":
    main()
