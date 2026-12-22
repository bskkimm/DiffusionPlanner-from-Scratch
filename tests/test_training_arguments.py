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
