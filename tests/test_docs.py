import hashlib
import json
import re
from pathlib import Path

from diffusion_planner import PlannerConfig

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_local_links_and_recipes():
    for document in (ROOT / "README.md", ROOT / "COMMAND_GUIDE.md", ROOT / "docs/paper-to-code.md"):
        text = document.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if target.startswith(("https://", "http://", "#", "mailto:")):
                continue
            path = target.split("#", 1)[0]
            assert (document.parent / path).exists(), (document, target)
    for name in ("paper-model", "smoke-model"):
        config = json.loads((ROOT / "configs" / f"{name}.json").read_text())
        PlannerConfig(**config)


def test_results_manifest_does_not_claim_unmeasured_results():
    result = json.loads((ROOT / "reports/results.json").read_text())
    assert result["paper_results_reproduced"] is False
    assert result["real_dataset"] is None
    assert result["official_closed_loop_metrics"] is None


def test_results_manifest_matches_recorded_evidence():
    result = json.loads((ROOT / "reports/results.json").read_text())
    for name in ("synthetic_diagnostic", "synthetic_evaluation"):
        entry = result[name]
        config = ROOT / entry["model_config"]
        assert hashlib.sha256(config.read_bytes()).hexdigest() == entry["model_config_sha256"]
        outputs = entry.get("outputs", [entry.get("output")])
        assert all((ROOT / output).is_file() for output in outputs)
    evaluation = json.loads((ROOT / result["synthetic_evaluation"]["output"]).read_text())
    for key in ("code_revision", "checkpoint_sha256", "data_identity", "seed"):
        assert result["synthetic_evaluation"][key] == evaluation[key]
    for key, value in result["synthetic_evaluation"]["metrics"].items():
        assert evaluation[key] == value


def test_direct_dependency_pins_match_cpu_locks():
    for version in ("311", "312"):
        root = ROOT / "requirements"
        requested = {
            line.strip().lower()
            for line in (root / f"cpu-py{version}.in").read_text().splitlines()
            if line.strip() and not line.startswith(("#", "-"))
        }
        locked = {
            line.strip().lower()
            for line in (root / f"cpu-py{version}.lock").read_text().splitlines()
            if line and not line.startswith(("#", "-", " "))
        }
        assert requested <= locked, requested - locked
