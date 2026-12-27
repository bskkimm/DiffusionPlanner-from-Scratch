import json

import pytest

from diffusion_planner import distributed_train, train


@pytest.mark.parametrize("trainer", [train.main, distributed_train.main])
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--lr", "nan"),
        ("--lr", "inf"),
        ("--planning-weight", "nan"),
        ("--planning-weight", "inf"),
        ("--planning-weight", "-0.1"),
    ],
)
def test_invalid_training_scalars_rejected_before_data_access(trainer, option, value, capsys):
    with pytest.raises(SystemExit) as error:
        trainer(
            [
                "--data-dir",
                "unused",
                "--manifest",
                "unused",
                "--output",
                "unused",
                "--epochs",
                "1",
                option,
                value,
            ]
        )
    assert error.value.code == 2
    expected = "learning rate" if option == "--lr" else "planning weight"
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("trainer", [train.main, distributed_train.main])
def test_other_invalid_arguments_do_not_blame_learning_rate(trainer, capsys):
    with pytest.raises(SystemExit):
        trainer(
            ["--data-dir", "unused", "--manifest", "unused", "--output", "unused", "--epochs", "0"]
        )
    error = capsys.readouterr().err
    assert "epochs" in error
    assert "learning rate must" not in error


def test_duplicate_open_loop_seeds_rejected_before_data_access(capsys):
    with pytest.raises(SystemExit) as error:
        train.main(
            [
                "--data-dir",
                "unused",
                "--manifest",
                "unused",
                "--open-loop-manifest",
                "unused",
                "--open-loop-seeds",
                "17",
                "17",
                "--output",
                "unused",
                "--epochs",
                "1",
            ]
        )
    assert error.value.code == 2
    assert "invalid open-loop monitoring settings" in capsys.readouterr().err


def test_manifest_sources_recognizes_split_and_direct_shard_layouts(tmp_path):
    source_a = "a" * 64
    source_b = "b" * 64
    manifest = tmp_path / "monitor.json"
    manifest.write_text(
        json.dumps(
            [
                f"shards/validation/{source_a}/scene-a.npz",
                f"shards/{source_b}/scene-b.npz",
                "shards/not-a-source/scene-c.npz",
            ]
        )
    )

    assert train.manifest_sources(manifest) == {source_a, source_b}


def test_cosine_decay_updates_scale_to_manifest_batch_accumulation_and_epochs():
    assert (
        train.cosine_decay_updates(
            sample_count=998_065,
            batch_size=16,
            accumulation_steps=1,
            warmup_steps=2_500,
            end_epoch=6,
        )
        == 371_780
    )
    assert (
        train.cosine_decay_updates(
            sample_count=998_065,
            batch_size=16,
            accumulation_steps=2,
            warmup_steps=100,
            end_epoch=6,
        )
        == 187_040
    )


def test_cosine_end_epoch_rejects_warmup_that_reaches_past_schedule():
    with pytest.raises(ValueError, match="warmup must finish"):
        train.cosine_decay_updates(
            sample_count=8,
            batch_size=4,
            accumulation_steps=1,
            warmup_steps=2,
            end_epoch=1,
        )


def test_cosine_end_epoch_derives_and_records_decay_steps(tmp_path, monkeypatch):
    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps(["a.npz", "b.npz", "c.npz", "d.npz", "e.npz"]))
    captured = {}
    monkeypatch.setattr(train, "dataset_identity", lambda *args, **kwargs: "identity")
    monkeypatch.setattr(
        train,
        "_run_locked",
        lambda args, config, identity, output, checkpoint, parser, recipe: captured.update(
            decay_steps=args.decay_steps, recipe_decay_steps=recipe["decay_steps"]
        ),
    )

    train.main(
        [
            "--data-dir",
            str(tmp_path),
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "run"),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--warmup-steps",
            "1",
            "--cosine-end-epoch",
            "2",
        ]
    )

    assert captured == {"decay_steps": 5, "recipe_decay_steps": 5}
