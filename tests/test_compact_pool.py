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
    (tmp_path / "shard-receipt.json").write_text(
        json.dumps(
            {"source": "sample-id", "split": "train", "files": {file.name: module.digest(file)}}
        )
    )
    assert module.checked_shard(tmp_path, "sample-id", "train") == [
        "shards/train/sample-id/sample.npz"
    ]
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        module.checked_shard(tmp_path, "sample-id", "train")
