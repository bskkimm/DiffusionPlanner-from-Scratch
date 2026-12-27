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
