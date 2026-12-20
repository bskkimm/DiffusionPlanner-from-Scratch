"""Verify and combine all disjoint partitions of one prepared-data job."""

import argparse
import fcntl
import json
from pathlib import Path

from prepare_compact_pool import (
    atomic_json,
    digest,
    inventory,
    partition_sources,
    verify_publication,
)


def publish_once(path, value):
    """Allow crash recovery only when any existing output is exactly expected."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"existing combined output differs: {path}")
        return
    atomic_json(path, value)


def combine(root, count):
    if count < 1:
        raise ValueError("at least one partition is required")
    parts = [root / f"part-{i}" for i in range(count)]
    out = {"train": [], "validation": []}
    all_sources = {"train": set(), "validation": set()}
    common = None
    all_inventory = None
    provenance = []
    for index, part in enumerate(parts):
        state = part / "job.json"
        job = json.loads(state.read_text())
        marker = json.loads((part / "DATASET_READY.json").read_text())
        if job["partitions"] != count or job["partition_index"] != index:
            raise ValueError(f"partition identity mismatch: {part}")
        if digest(Path(job["splitter"])) != job["splitter_sha256"]:
            raise ValueError("official splitter changed")
        if all_inventory is None:
            all_inventory = inventory(Path(job["pool"]), Path(job["splitter"]))
        if partition_sources(all_inventory, count, index) != job["sources"]:
            raise ValueError(f"partition inventory changed: {part}")
        verify_publication(part, marker, state, job["sources"])
        comparable = {
            k: v
            for k, v in job.items()
            if k
            not in {
                "sources",
                "partition_index",
                "train_goal",
                "validation_goal",
                "reuse_from",
                "reuse_job_sha256",
            }
        }
        if common is None:
            common = comparable
        elif comparable != common:
            raise ValueError("partition recipes or environments do not match")
        for split in out:
            source_set = set(job["sources"][split])
            if all_sources[split] & source_set:
                raise ValueError(f"overlapping {split} source partitions")
            all_sources[split].update(source_set)
            names = json.loads((part / f"{split}.json").read_text())
            out[split].extend(f"part-{index}/{name}" for name in names)
        provenance.append(
            {
                "partition": index,
                "job_sha256": digest(state),
                "marker_sha256": digest(part / "DATASET_READY.json"),
            }
        )
    if all_sources["train"] & all_sources["validation"]:
        raise ValueError("train and validation source logs overlap")
    if any(len(names) != len(set(names)) for names in out.values()):
        raise ValueError("duplicate sample paths")
    marker = root / "COMBINED_DATASET_READY.json"
    for split, names in out.items():
        publish_once(root / f"{split}.json", names)
    publish_once(
        marker,
        {
            "train": len(out["train"]),
            "validation": len(out["validation"]),
            "manifests": {s: digest(root / f"{s}.json") for s in out},
            "partitions": provenance,
        },
    )
    return {split: len(names) for split, names in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--partitions", type=int, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / ".combine.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(combine(root, args.partitions), indent=2))


if __name__ == "__main__":
    main()
