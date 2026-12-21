"""Derive a disjoint log holdout from a verified combined compact-data manifest.

The original dataset and official validation split are never changed. This is
an additional practical split, not the official nuPlan benchmark split.
"""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    fd, name = tempfile.mkstemp(prefix=".manifest-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def source_id(name, split):
    p = PurePosixPath(name)
    parts = p.parts
    if (
        p.is_absolute()
        or len(parts) != 5
        or not parts[0].startswith("part-")
        or parts[1:3] != ("shards", split)
        or len(parts[3]) != 64
        or not parts[4].endswith(".npz")
        or any(x in (".", "..") for x in parts)
    ):
        raise ValueError(f"invalid source path: {name}")
    return parts[3]


def derive(root, output, holdout):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("derived output must be outside the original dataset")
    marker = json.loads((root / "COMBINED_DATASET_READY.json").read_text())
    lists = {}
    for split in ("train", "validation"):
        path = root / f"{split}.json"
        if sha256(path) != marker["manifests"][split]:
            raise ValueError(f"{split} manifest does not match combined marker")
        names = json.loads(path.read_text())
        if len(names) != marker[split] or len(set(names)) != len(names):
            raise ValueError(f"{split} manifest contains duplicates or wrong count")
        lists[split] = names
    train_sources = {source_id(name, "train") for name in lists["train"]}
    val_sources = {source_id(name, "validation") for name in lists["validation"]}
    if train_sources & val_sources or holdout not in train_sources:
        raise ValueError("source splits overlap or holdout is absent from train")
    data_dir = root.parent
    prefix = root.name + "/"
    heldout = [prefix + x for x in lists["train"] if source_id(x, "train") == holdout]
    train = [prefix + x for x in lists["train"] if source_id(x, "train") != holdout]
    validation = [prefix + x for x in lists["validation"]]
    if not train or not heldout or not validation:
        raise ValueError("derived splits must be nonempty")
    output.mkdir(parents=True, exist_ok=False)
    for name, values in (("train", train), ("validation", validation), ("holdout", heldout)):
        write_json(output / f"{name}.json", values)
    info = {
        "format": "practical-log-holdout-v1",
        "data_dir": str(data_dir),
        "original_dataset": str(root),
        "original_marker_sha256": sha256(root / "COMBINED_DATASET_READY.json"),
        "holdout_source": holdout,
        "counts": {"train": len(train), "validation": len(validation), "holdout": len(heldout)},
        "manifest_sha256": {
            name: sha256(output / f"{name}.json") for name in ("train", "validation", "holdout")
        },
        "note": "Holdout is carved from official train, not an official nuPlan split.",
    }
    write_json(output / "DERIVED_READY.json", info)
    return info


def derive_groups(root, output, groups):
    """Publish named, disjoint source-log holdouts from a combined dataset."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("derived output must be outside the original dataset")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups must be a nonempty name-to-source-list object")
    source_group = {}
    for name, sources in groups.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name)
            or name in {"train", "validation"}
        ):
            raise ValueError("invalid or reserved holdout group name")
        if not isinstance(sources, list) or not sources:
            raise ValueError("each group must contain a nonempty source list")
        for source in sources:
            if not isinstance(source, str) or source in source_group:
                raise ValueError("holdout source is invalid or appears more than once")
            source_group[source] = name
    marker = json.loads((root / "COMBINED_DATASET_READY.json").read_text())
    lists = {}
    for split in ("train", "validation"):
        path = root / f"{split}.json"
        if sha256(path) != marker["manifests"][split]:
            raise ValueError(f"{split} manifest does not match combined marker")
        names = json.loads(path.read_text())
        if len(names) != marker[split] or len(set(names)) != len(names):
            raise ValueError(f"{split} manifest contains duplicates or wrong count")
        lists[split] = names
    train_sources = {source_id(name, "train") for name in lists["train"]}
    val_sources = {source_id(name, "validation") for name in lists["validation"]}
    if train_sources & val_sources or not set(source_group) <= train_sources:
        raise ValueError("source splits overlap or holdout is absent from train")
    prefix = root.name + "/"
    result = {"train": [], "validation": [prefix + n for n in lists["validation"]]}
    result.update({name: [] for name in groups})
    for name in lists["train"]:
        result[source_group.get(source_id(name, "train"), "train")].append(prefix + name)
    if any(not values for values in result.values()):
        raise ValueError("derived splits must be nonempty")
    output.mkdir(parents=True, exist_ok=False)
    for name, values in result.items():
        write_json(output / f"{name}.json", values)
    info = {
        "format": "practical-grouped-log-holdout-v1",
        "data_dir": str(root.parent),
        "original_dataset": str(root),
        "original_marker_sha256": sha256(root / "COMBINED_DATASET_READY.json"),
        "holdout_groups": groups,
        "counts": {name: len(values) for name, values in result.items()},
        "manifest_sha256": {name: sha256(output / f"{name}.json") for name in result},
        "note": "Holdouts are carved from official train, not official nuPlan splits.",
    }
    write_json(output / "DERIVED_READY.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--holdout-source")
    selection.add_argument(
        "--holdout-groups", type=Path, help="JSON mapping group names to source IDs"
    )
    args = parser.parse_args()
    info = (
        derive_groups(args.root, args.output, json.loads(args.holdout_groups.read_text()))
        if args.holdout_groups
        else derive(args.root, args.output, args.holdout_source)
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
