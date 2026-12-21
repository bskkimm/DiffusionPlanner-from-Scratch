"""Audit pinned releases, normalizing PyTorch's wheel-only local version suffix.

The vulnerability API recognizes the PyPI release (for example 2.15.0), not
its official +cpu wheel variant. This checks published release advisories; it
does not verify wheel hashes or prove absence of vulnerabilities.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def normalized_lock(text: str) -> str:
    normalized, count = re.subn(r"(?m)^(torch==[0-9]+(?:\.[0-9]+)+)\+cpu$", r"\1", text)
    if count != 1:
        raise ValueError("expected exactly one pinned PyTorch CPU wheel")
    return normalized


def normalized_hashed_lock(text: str) -> str:
    """Extract exact versions from a hash-pinned lock for the advisory API."""
    pins = []
    names = set()
    has_hash = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            if pins and not has_hash:
                raise ValueError("every GPU lock entry must contain a SHA-256 hash")
            pin = stripped.removesuffix("\\").strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9][A-Za-z0-9_.+!-]*", pin):
                raise ValueError("GPU lock must contain only exact version pins")
            name = re.sub(r"[-_.]+", "-", pin.split("==", 1)[0]).lower()
            if name in names:
                raise ValueError("GPU lock contains a duplicate package")
            names.add(name)
            pins.append(pin)
            has_hash = False
        elif stripped.startswith("--hash="):
            if not pins or not re.fullmatch(r"--hash=sha256:[0-9a-f]{64}\s*\\?", stripped):
                raise ValueError("invalid GPU lock hash")
            has_hash = True
        else:
            raise ValueError("unexpected GPU lock line")
    if not pins or not has_hash or sum(pin.startswith("torch==") for pin in pins) != 1:
        raise ValueError("GPU lock must have hashed entries and exactly one PyTorch version")
    result = "\n".join(pins) + "\n"
    return re.sub(r"(?m)^(torch==[0-9]+(?:\.[0-9]+)+)\+cu[0-9]+$", r"\1", result)


def audit(path_to_lock: Path, *, normalizer=normalized_lock) -> None:
    lock = path_to_lock.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="planner-audit-") as directory:
        path = Path(directory) / "requirements.txt"
        path.write_text(normalizer(lock), encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--disable-pip",
                "--no-deps",
                "-r",
                str(path),
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"audit could not complete: {result.stderr}")
    report = json.loads(result.stdout)
    skipped = [item for item in report["dependencies"] if "skip_reason" in item]
    findings = [item for item in report["dependencies"] if item.get("vulns")]
    if skipped or findings or result.returncode != 0:
        raise RuntimeError(f"audit findings={findings}, skipped={skipped}")
    print(f"{path_to_lock}: audited {len(report['dependencies'])} versions; no advisories or skips")


def main() -> None:
    for path_to_lock in (Path("requirements/cpu-py311.lock"), Path("requirements/cpu-py312.lock")):
        audit(path_to_lock)
    audit(Path("requirements/gpu-py311-cu132.lock"), normalizer=normalized_hashed_lock)


if __name__ == "__main__":
    main()
