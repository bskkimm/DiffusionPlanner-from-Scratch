from pathlib import Path

import pytest

from scripts.audit_lock import normalized_hashed_lock, normalized_lock


def test_normalizes_only_one_pytorch_cpu_release():
    assert normalized_lock("torch==2.15.0+cpu\nnumpy==1.26.4\n") == (
        "torch==2.15.0\nnumpy==1.26.4\n"
    )
    with pytest.raises(ValueError, match="exactly one"):
        normalized_lock("numpy==1.26.4\n")
    with pytest.raises(ValueError, match="exactly one"):
        normalized_lock("torch==2.15.0+cpu\ntorch==2.14.0+cpu\n")


def test_hashed_gpu_lock_requires_unique_pins_and_hashes():
    digest = "a" * 64
    text = (
        f"torch==2.15.0 \\\n    --hash=sha256:{digest}\n"
        f"numpy==2.4.6 \\\n    --hash=sha256:{digest}\n"
    )
    assert normalized_hashed_lock(text) == "torch==2.15.0\nnumpy==2.4.6\n"
    assert normalized_hashed_lock(text.replace("torch==2.15.0", "torch==2.15.0+cu132")) == (
        "torch==2.15.0\nnumpy==2.4.6\n"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        normalized_hashed_lock(f"torch==2.15.0\nnumpy==2.4.6\n    --hash=sha256:{digest}\n")
    with pytest.raises(ValueError, match="duplicate"):
        normalized_hashed_lock(text + f"torch==2.15.0\n    --hash=sha256:{digest}\n")
    with pytest.raises(ValueError, match="exact version"):
        normalized_hashed_lock(f"torch>=2\n    --hash=sha256:{digest}\n")


def test_gpu_training_lock_uses_lightweight_tracking_client():
    lock = Path(__file__).resolve().parents[1] / "requirements/gpu-py311-cu132.lock"
    packages = {
        line.split("==", 1)[0] for line in normalized_hashed_lock(lock.read_text()).splitlines()
    }
    assert "mlflow-skinny" in packages
    assert not {"mlflow", "matplotlib", "pillow"} & packages
