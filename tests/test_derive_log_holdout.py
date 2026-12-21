"""Derived holdouts must preserve source-level split isolation."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "derive_log_holdout", Path(__file__).resolve().parents[1] / "scripts/derive_log_holdout.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_derive_holdout_preserves_train_validation_and_detects_tampering(tmp_path):
    root = tmp_path / "original"
    root.mkdir()
    a, b, c = "a" * 64, "b" * 64, "c" * 64
    train = [f"part-0/shards/train/{a}/a.npz", f"part-1/shards/train/{b}/b.npz"]
    validation = [f"part-0/shards/validation/{c}/c.npz"]
    (root / "train.json").write_text(json.dumps(train))
    (root / "validation.json").write_text(json.dumps(validation))
    marker = {
        "train": 2,
        "validation": 1,
        "manifests": {
            "train": module.sha256(root / "train.json"),
            "validation": module.sha256(root / "validation.json"),
        },
    }
    (root / "COMBINED_DATASET_READY.json").write_text(json.dumps(marker))
    out = tmp_path / "derived"
    info = module.derive(root, out, a)
    assert info["counts"] == {"train": 1, "validation": 1, "holdout": 1}
    assert json.loads((out / "holdout.json").read_text()) == ["original/" + train[0]]
    assert json.loads((out / "train.json").read_text()) == ["original/" + train[1]]
    (root / "validation.json").write_text("[]")
    with pytest.raises(ValueError, match="marker"):
        module.derive(root, tmp_path / "corrupt", a)


def test_rejects_unsafe_or_wrong_split_paths():
    with pytest.raises(ValueError, match="invalid source path"):
        module.source_id("part-0/shards/validation/" + "a" * 64 + "/x.npz", "train")
    with pytest.raises(ValueError, match="invalid source path"):
        module.source_id("../outside.npz", "train")
