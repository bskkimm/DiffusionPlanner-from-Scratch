import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "select_preflight_subset",
    Path(__file__).resolve().parents[1] / "scripts/select_preflight_subset.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_city_selection_is_reproducible_and_excludes_entire_source(tmp_path):
    a, b, c = (ch * 64 for ch in "abc")
    names = [
        f"dataset/part-0/shards/train/{a}/boston_one.npz",
        f"dataset/part-1/shards/train/{a}/boston_two.npz",
        f"dataset/part-0/shards/train/{b}/boston_three.npz",
        f"dataset/part-0/shards/train/{b}/boston_four.npz",
        f"dataset/part-0/shards/train/{c}/singapore_one.npz",
    ]
    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps(names))
    excluded = tmp_path / "excluded.json"
    excluded.write_text(json.dumps([names[0]]))
    first = module.select(
        manifest,
        tmp_path / "one",
        seed=7,
        city_counts={"boston": 2, "singapore": 1},
        exclude=excluded,
    )
    second = module.select(
        manifest,
        tmp_path / "two",
        seed=7,
        city_counts={"boston": 2, "singapore": 1},
        exclude=excluded,
    )
    selected = json.loads((tmp_path / "one/train.json").read_text())
    assert set(selected) == set(names[2:])
    assert first["output_manifest_sha256"] == second["output_manifest_sha256"]
    assert first["source_log_count"] == 2
    assert (tmp_path / "one/SUBSET_READY.json").is_file()
    assert (
        module.select(
            manifest,
            tmp_path / "one",
            seed=7,
            city_counts={"boston": 2, "singapore": 1},
            exclude=excluded,
        )
        == first
    )
    (tmp_path / "one/train.json").write_text("[]")
    with pytest.raises(ValueError, match="incomplete or does not match"):
        module.select(
            manifest,
            tmp_path / "one",
            seed=7,
            city_counts={"boston": 2, "singapore": 1},
            exclude=excluded,
        )
    with pytest.raises(ValueError, match="too few"):
        module.select(
            manifest, tmp_path / "short", seed=7, city_counts={"boston": 3}, exclude=excluded
        )


def test_uniform_selection_and_unsafe_path_rejection(tmp_path):
    a = "a" * 64
    names = [f"dataset/part-0/shards/train/{a}/boston_{i}.npz" for i in range(5)]
    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps(names))
    info = module.select(manifest, tmp_path / "selected", seed=11, count=3)
    assert info["sample_count"] == 3
    assert len(set(json.loads((tmp_path / "selected/train.json").read_text()))) == 3
    with pytest.raises(ValueError, match="invalid training scene"):
        module.scene_identity("../outside.npz")
