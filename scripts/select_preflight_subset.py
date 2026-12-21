"""Select a reproducible, log-aware nuPlan preflight subset from a train manifest.

The output contains references to existing data only. This is a diagnostic
sample, not an official nuPlan split or a guarantee of representativeness.
"""

import argparse
import collections
import hashlib
import json
import os
import platform
import random
import tempfile
from pathlib import Path, PurePosixPath


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scene_identity(name):
    if not isinstance(name, str):
        raise ValueError("manifest entries must be paths")
    path = PurePosixPath(name)
    parts = path.parts
    if (
        path.is_absolute()
        or str(path) != name
        or len(parts) != 6
        or not parts[1].startswith("part-")
        or parts[2:4] != ("shards", "train")
        or len(parts[4]) != 64
        or any(ch not in "0123456789abcdef" for ch in parts[4])
        or not parts[5].endswith(".npz")
        or any(part in (".", "..") for part in parts)
    ):
        raise ValueError(f"invalid training scene path: {name}")
    stem = parts[5][:-4]
    if "_" not in stem or not stem.rsplit("_", 1)[1]:
        raise ValueError(f"scene filename lacks city and token: {name}")
    city = stem.rsplit("_", 1)[0]
    if not city:
        raise ValueError(f"scene filename lacks city: {name}")
    return city, "/".join(parts[:5])


def select(manifest, output, *, seed, count=None, city_counts=None, max_logs=50, exclude=None):
    manifest, output = Path(manifest), Path(output)
    source_bytes = manifest.read_bytes()
    names = json.loads(source_bytes)
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("training manifest must be a nonempty list of unique paths")
    if (count is None) == (city_counts is None) or max_logs < 1:
        raise ValueError("choose either a total count or city counts; max logs must be positive")
    identities = {name: scene_identity(name) for name in names}
    excluded = set()
    excluded_digest = None
    if exclude is not None:
        excluded_bytes = Path(exclude).read_bytes()
        excluded_digest = hashlib.sha256(excluded_bytes).hexdigest()
        excluded_names = json.loads(excluded_bytes)
        if not isinstance(excluded_names, list) or not excluded_names:
            raise ValueError("excluded manifest must be a nonempty list")
        excluded = {PurePosixPath(scene_identity(name)[1]).name for name in excluded_names}
    eligible = [name for name in names if PurePosixPath(identities[name][1]).name not in excluded]
    rng = random.Random(seed)
    if count is not None:
        if not isinstance(count, int) or isinstance(count, bool) or not 0 < count <= len(eligible):
            raise ValueError("invalid total sample count")
        chosen = rng.sample(eligible, count)
    else:
        if not isinstance(city_counts, dict) or not city_counts:
            raise ValueError("city counts must be a nonempty object")
        groups = collections.defaultdict(lambda: collections.defaultdict(list))
        source_paths = {}
        source_cities = {}
        for name in eligible:
            city, log = identities[name]
            source = PurePosixPath(log).name
            if source in source_cities and source_cities[source] != city:
                raise ValueError("one source log has multiple city labels")
            source_cities[source] = city
            source_paths[source] = min(source_paths.get(source, log), log)
        for name in eligible:
            city, log = identities[name]
            groups[city][source_paths[PurePosixPath(log).name]].append(name)
        chosen = []
        for city, goal in city_counts.items():
            if (
                not isinstance(goal, int)
                or isinstance(goal, bool)
                or goal < 1
                or city not in groups
            ):
                raise ValueError(f"invalid or unavailable city count: {city}")
            logs = sorted(groups[city])
            logs = rng.sample(logs, min(max_logs, len(logs)))
            pool = sorted(name for log in logs for name in groups[city][log])
            if goal > len(pool):
                raise ValueError(f"selected logs contain too few scenes for {city}")
            chosen.extend(rng.sample(pool, goal))
        rng.shuffle(chosen)
    input_digest = hashlib.sha256(source_bytes).hexdigest()
    if sha256(manifest) != input_digest or (exclude and sha256(exclude) != excluded_digest):
        raise ValueError("an input manifest changed during selection")
    city_totals = collections.Counter(identities[name][0] for name in chosen)
    output_digest = hashlib.sha256((json.dumps(chosen, indent=2) + "\n").encode()).hexdigest()
    info = {
        "format": "nuplan-preflight-subset-v1",
        "seed": seed,
        "python": platform.python_version(),
        "input_manifest_sha256": input_digest,
        "excluded_manifest_sha256": excluded_digest,
        "output_manifest_sha256": output_digest,
        "selection_mode": "uniform" if count is not None else "city_counts",
        "requested_city_counts": city_counts,
        "sample_count": len(chosen),
        "city_counts": dict(city_totals),
        "source_log_count": len({PurePosixPath(identities[name][1]).name for name in chosen}),
        "max_logs_per_city": max_logs if city_counts is not None else None,
        "note": "Diagnostic selection only; preserve source-level split isolation.",
    }
    if output.exists():
        marker = output / "SUBSET_READY.json"
        selected = output / "train.json"
        if (
            not marker.is_file()
            or not selected.is_file()
            or json.loads(marker.read_text()) != info
            or sha256(selected) != output_digest
        ):
            raise ValueError("existing subset is incomplete or does not match the selection")
        return info
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "train.json", chosen)
    write_json(output / "SUBSET_READY.json", info)
    return info


def write_json(path, value):
    fd, temp = tempfile.mkstemp(prefix=".subset-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-logs-per-city", type=int, default=50)
    parser.add_argument("--exclude-manifest", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--count", type=int)
    mode.add_argument("--city-counts", type=Path, help="JSON object of city to sample count")
    args = parser.parse_args()
    counts = json.loads(args.city_counts.read_text()) if args.city_counts else None
    print(
        json.dumps(
            select(
                args.manifest,
                args.output,
                seed=args.seed,
                count=args.count,
                city_counts=counts,
                max_logs=args.max_logs_per_city,
                exclude=args.exclude_manifest,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
