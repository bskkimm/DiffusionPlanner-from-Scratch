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
    duplicate = pool / "receipts" / "duplicate.json"
    duplicate.write_text((pool / "receipts" / ("a" * 64 + ".json")).read_text())
    with pytest.raises(ValueError, match="duplicate source"):
        module.inventory(pool, splitter)
    duplicate.unlink()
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


def test_source_partitions_are_disjoint_and_cover_each_split():
    sources = {"train": list("abcdefgh"), "validation": list("1234")}
    parts = [module.partition_sources(sources, 4, i) for i in range(4)]
    for split, expected in sources.items():
        actual = [item for part in parts for item in part[split]]
        assert sorted(actual) == sorted(expected)
        assert len(actual) == len(set(actual))
    with pytest.raises(ValueError, match="invalid"):
        module.partition_sources(sources, 4, 4)


def test_combiner_checks_partition_identity_and_is_idempotent(tmp_path, monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    combine_module = importlib.import_module("combine_compact_pools")
    pool = tmp_path / "pool"
    (pool / "receipts").mkdir(parents=True)
    splitter = tmp_path / "split.yaml"
    splitter.write_text("log_splits:\n  train: [t0, t1]\n  val: [v0, v1]\n")
    for split, label, key in (
        ("train", "t0", "a"),
        ("train", "t1", "b"),
        ("validation", "v0", "c"),
        ("validation", "v1", "d"),
    ):
        source = key * 64
        (pool / source).mkdir()
        (pool / source / "manifest.json").write_text(
            json.dumps({"source_sha256": source, "source_name": label + ".db"})
        )
        (pool / "receipts" / (key + ".json")).write_text(
            json.dumps(
                {
                    "sha256": source,
                    "source": "/data/" + label + ".db",
                    "split": split,
                    "status": "converted",
                }
            )
        )
    all_sources = module.inventory(pool, splitter)
    root = tmp_path / "combined"
    root.mkdir()
    for index in range(2):
        part = root / f"part-{index}"
        part.mkdir()
        sources = module.partition_sources(all_sources, 2, index)
        job = {
            "partitions": 2,
            "partition_index": index,
            "pool": str(pool),
            "splitter": str(splitter),
            "splitter_sha256": module.digest(splitter),
            "sources": sources,
            "per_log": 1,
        }
        (part / "job.json").write_text(json.dumps(job))
        for split, ids in sources.items():
            source = ids[0]
            shard = part / "shards" / split / source
            shard.mkdir(parents=True)
            sample = shard / "sample.npz"
            sample.write_bytes((split + str(index)).encode())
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
            (part / f"{split}.json").write_text(json.dumps([f"shards/{split}/{source}/sample.npz"]))
        marker = {
            "train": 1,
            "validation": 1,
            "job_sha256": module.digest(part / "job.json"),
            "manifest_sha256": {s: module.digest(part / f"{s}.json") for s in sources},
        }
        (part / "DATASET_READY.json").write_text(json.dumps(marker))
    assert combine_module.combine(root, 2) == {"train": 2, "validation": 2}
    before = (root / "train.json").read_bytes()
    assert combine_module.combine(root, 2) == {"train": 2, "validation": 2}
    assert (root / "train.json").read_bytes() == before
    (root / "train.json").write_text("[]")
    with pytest.raises(ValueError, match="differs"):
        combine_module.combine(root, 2)


def test_timed_out_child_temp_is_cleaned_with_stage(tmp_path):
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmp_path) as stage:
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run(
                [sys.executable, "-c", "import tempfile,time; tempfile.mkdtemp(); time.sleep(5)"],
                env=module.staging_environment(stage),
                timeout=0.5,
                check=True,
            )
        assert list(Path(stage).iterdir())
    assert list(tmp_path.iterdir()) == []


def test_reuse_verifies_old_recipe_and_copies_completed_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "REUSABLE_PILOT_SHA256", "old-pilot")
    monkeypatch.setattr(module, "REUSABLE_COORDINATOR_SHA256", "old-coordinator")
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    source = "a" * 64
    job = {
        "pilot_sha256": "new-pilot",
        "coordinator_sha256": "new-coordinator",
        "sources": {"train": [source], "validation": ["b" * 64]},
        "per_log": 400,
        "reuse_from": str(old),
        "reuse_job_sha256": "parent",
    }
    prior = {k: v for k, v in job.items() if k not in {"reuse_from", "reuse_job_sha256"}}
    prior.update({"pilot_sha256": "old-pilot", "coordinator_sha256": "old-coordinator"})
    (old / "job.json").write_text(json.dumps(prior))
    job["reuse_job_sha256"] = module.digest(old / "job.json")
    shard = old / "shards" / "train" / source
    shard.mkdir(parents=True)
    (shard / "sample.npz").write_bytes(b"verified")
    (shard / "pilot-report.json").write_text("{}")
    (shard / "shard-receipt.json").write_text(
        json.dumps(
            {
                "source": source,
                "split": "train",
                "files": {"sample.npz": module.digest(shard / "sample.npz")},
                "report_sha256": module.digest(shard / "pilot-report.json"),
            }
        )
    )
    module.reuse_verified_shards(old, new, job)
    copy = new / "shards" / "train" / source / "sample.npz"
    assert copy.read_bytes() == b"verified"
    assert copy.stat().st_ino != (shard / "sample.npz").stat().st_ino
    (shard / "sample.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        module.reuse_verified_shards(old, new, job)
