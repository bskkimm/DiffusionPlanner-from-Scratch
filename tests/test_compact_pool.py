"""Verify shared-pool split enforcement and shard integrity checks."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compact_pool", Path(__file__).resolve().parents[1] / "scripts/prepare_compact_pool.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_inventory_rejects_wrong_split_and_duplicate_source(tmp_path):
    pool = tmp_path / "pool"
    (pool / "receipts").mkdir(parents=True)
    splitter = tmp_path / "split.yaml"
    splitter.write_text("log_splits:\n  train: [train_log]\n  val: [val_log]\n")
    for split, name, key in (("train", "train_log", "a" * 64), ("validation", "val_log", "b" * 64)):
        (pool / key).mkdir()
        (pool / key / "manifest.json").write_text(
            json.dumps({"source_sha256": key, "source_name": name + ".db"})
        )
        (pool / "receipts" / (key + ".json")).write_text(
            json.dumps(
                {
                    "sha256": key,
                    "source": "/data/" + name + ".db",
                    "split": split,
                    "status": "converted",
                }
            )
        )
    result = module.inventory(pool, splitter)
    assert result == {"train": ["a" * 64], "validation": ["b" * 64]}
    splitter.write_text("log_splits:\n  train: [val_log]\n  val: [train_log]\n")
    with pytest.raises(ValueError, match="does not belong"):
        module.inventory(pool, splitter)


def test_shard_verification_detects_changed_file(tmp_path):
    file = tmp_path / "sample.npz"
    file.write_bytes(b"valid sample")
    report = tmp_path / "pilot-report.json"
    report.write_text("{}")
    (tmp_path / "shard-receipt.json").write_text(
        json.dumps(
            {
                "source": "sample-id",
                "split": "train",
                "files": {file.name: module.digest(file)},
                "report_sha256": module.digest(report),
            }
        )
    )
    assert module.checked_shard(tmp_path, "sample-id", "train") == [
        "shards/train/sample-id/sample.npz"
    ]
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        module.checked_shard(tmp_path, "sample-id", "train")


def test_published_manifests_detect_mutation(tmp_path):
    state = tmp_path / "job.json"
    state.write_text("{}")
    sources = {"train": ["a" * 64], "validation": ["b" * 64]}
    hashes = {}
    for split, ids in sources.items():
        source = ids[0]
        shard = tmp_path / "shards" / split / source
        shard.mkdir(parents=True)
        sample = shard / "sample.npz"
        sample.write_bytes(split.encode())
        report = shard / "pilot-report.json"
        report.write_text("{}")
        (shard / "shard-receipt.json").write_text(
            json.dumps(
                {
                    "source": source,
                    "split": split,
                    "files": {sample.name: module.digest(sample)},
                    "report_sha256": module.digest(report),
                }
            )
        )
        manifest = tmp_path / f"{split}.json"
        manifest.write_text(json.dumps([f"shards/{split}/{source}/sample.npz"]))
        hashes[split] = module.digest(manifest)
    ready = {
        "train": 1,
        "validation": 1,
        "job_sha256": module.digest(state),
        "manifest_sha256": hashes,
    }
    module.verify_publication(tmp_path, ready, state, sources)
    (tmp_path / "train.json").write_text("[]")
    with pytest.raises(ValueError, match="manifest changed"):
        module.verify_publication(tmp_path, ready, state, sources)
