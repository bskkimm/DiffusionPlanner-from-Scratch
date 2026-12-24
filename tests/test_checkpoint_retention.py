from pathlib import Path

import pytest

from diffusion_planner import train, training


def test_retained_checkpoint_is_exact_and_never_overwrites(tmp_path):
    latest = tmp_path / "latest.pt"
    latest.write_bytes(b"checkpoint bytes")
    retained = tmp_path / "epochs" / "epoch-000002.pt"
    training.retain_checkpoint(latest, retained)
    assert retained.read_bytes() == latest.read_bytes()
    latest.write_bytes(b"newer checkpoint")
    with pytest.raises(FileExistsError):
        training.retain_checkpoint(latest, retained)
    assert retained.read_bytes() == b"checkpoint bytes"
    assert not list(retained.parent.glob(".retained-*"))


def test_retention_failure_does_not_publish_partial_checkpoint(tmp_path, monkeypatch):
    latest = tmp_path / "latest.pt"
    latest.write_bytes(b"checkpoint bytes")
    retained = tmp_path / "epochs" / "epoch-000002.pt"

    def fail_copy(original, target):
        target.write(b"partial")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(training.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="simulated disk failure"):
        training.retain_checkpoint(latest, retained)
    assert not retained.exists()
    assert not list(Path(retained.parent).glob(".retained-*"))
    assert latest.read_bytes() == b"checkpoint bytes"


@pytest.mark.parametrize(
    "option,value", [("--retain-every-epochs", "0"), ("--retain-first-epochs", "-1")]
)
def test_invalid_retention_interval_is_rejected_before_data_access(option, value, capsys):
    with pytest.raises(SystemExit) as error:
        train.main(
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
    assert "checkpoint interval" in capsys.readouterr().err
