import pytest

from diffusion_planner.train import main


def test_fixed_validation_seed_requires_validation_manifest(capsys):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--data-dir",
                "unused",
                "--manifest",
                "unused",
                "--output",
                "unused",
                "--epochs",
                "1",
                "--validation-seed",
                "17",
            ]
        )
    assert error.value.code == 2
    assert "requires --val-manifest" in capsys.readouterr().err


def test_fixed_validation_seed_rejects_out_of_range(capsys):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--data-dir",
                "unused",
                "--manifest",
                "unused",
                "--val-manifest",
                "unused",
                "--output",
                "unused",
                "--epochs",
                "1",
                "--validation-seed",
                str(2**64),
            ]
        )
    assert error.value.code == 2
    assert "seed range" in capsys.readouterr().err
