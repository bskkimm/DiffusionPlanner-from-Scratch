"""Check the publication notebook, its standalone twin and the editable figure inventory."""

import base64
import json
from pathlib import Path

import pytest

from scripts import build_notebook_figures as figures

ROOT = Path(__file__).resolve().parents[1]
FIGURE_IDS = {
    "pipeline",
    "inputs",
    "mixer",
    "context",
    "route-time",
    "dit",
    "assembly",
    "loss",
    "sample",
    "guidance",
    "metrics",
    "recovery",
}


def write_json(path, obj):
    indent = 1 if path.suffix == ".ipynb" else 2
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


@pytest.fixture
def project(tmp_path):
    assets = tmp_path / figures.ASSETS
    assets.mkdir(parents=True)
    (assets / "demo.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="60">'
        '<text x="10" y="30" font-family="DejaVu Sans">One worked token</text></svg>'
    )
    # A known independent, valid 1 × 1 PNG keeps integrity tests free of renderer dependencies.
    (assets / "demo.png").write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4"
            "//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
        )
    )
    (tmp_path / "model.py").write_text("value = 1\n")
    write_json(
        assets / "lessons.json",
        [
            {
                "id": "demo",
                "anchor": "lesson",
                "alt": "A token at x[0]",
                "caption": "One example.",
                "sources": ["model.py"],
            }
        ],
    )
    write_json(assets / "manifest.json", {"renderer": {}})
    write_json(
        tmp_path / figures.PRIMARY,
        {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"language_info": {"name": "python"}},
            "cells": [
                {
                    "cell_type": "markdown",
                    "id": "lesson",
                    "metadata": {},
                    "source": ["Teaching text."],
                },
                {
                    "cell_type": "code",
                    "id": "code",
                    "metadata": {},
                    "source": ["print(1)"],
                    "execution_count": None,
                    "outputs": [],
                },
            ],
        },
    )
    figures.write_files(tmp_path, figures.outputs(tmp_path, render=False))
    return tmp_path


def test_canonical_figures_are_complete_and_fresh():
    inventory = json.loads((ROOT / figures.ASSETS / "lessons.json").read_text())
    assert {row["id"] for row in inventory} == FIGURE_IDS
    publication = json.loads((ROOT / figures.PRIMARY).read_text())
    offline = json.loads((ROOT / figures.OFFLINE).read_text())
    cells = {c["id"]: c for c in offline["cells"]}
    for lesson in inventory:
        name = lesson["id"] + ".png"
        cell = cells[lesson["anchor"]]
        assert cell["cell_type"] == "markdown"
        source = "".join(cell["source"])
        assert source.count(f"](attachment:{name})") == 1
        assert lesson["caption"] in source
        assert (
            base64.b64decode(cell["attachments"].pop(name)["image/png"], validate=True)
            == (ROOT / figures.ASSETS / name).read_bytes()
        )
        if not cell["attachments"]:
            del cell["attachments"]
        source = source.replace(f"](attachment:{name})", f"](assets/architecture/{name})")
        cell["source"] = source.splitlines(keepends=True)
    assert publication == offline
    figures.check(ROOT, render=False)


def test_offline_uses_the_preview_bytes_and_preserves_all_other_content(project):
    primary = json.loads((project / figures.PRIMARY).read_text())
    offline = json.loads((project / figures.OFFLINE).read_text())
    cell = offline["cells"][0]
    attachment = cell.pop("attachments")
    assert attachment.keys() == {"demo.png"}
    encoded = attachment["demo.png"]["image/png"]
    assert (
        base64.b64decode(encoded, validate=True)
        == (project / figures.ASSETS / "demo.png").read_bytes()
    )
    source = "".join(cell["source"])
    assert r"![A token at x\[0\]](attachment:demo.png)" in source
    cell["source"] = source.replace("attachment:", "assets/architecture/").splitlines(keepends=True)
    assert primary == offline


def test_rebuilding_keeps_author_edits_and_refreshes_only_the_figure(project):
    primary_path = project / figures.PRIMARY
    notebook = json.loads(primary_path.read_text())
    notebook["cells"][0]["source"].append("\nAn author's note after the existing figure.\n")
    write_json(primary_path, notebook)
    lesson_path = project / figures.ASSETS / "lessons.json"
    lessons = json.loads(lesson_path.read_text())
    lessons[0]["caption"] = "A corrected example."
    write_json(lesson_path, lessons)

    figures.write_files(project, figures.outputs(project, render=False))
    figures.check(project, render=False)
    for name in (figures.PRIMARY, figures.OFFLINE):
        cell = json.loads((project / name).read_text())["cells"][0]
        source = "".join(cell["source"])
        assert source.count("Teaching text.") == source.count("An author's note") == 1
        assert source.count("A corrected example.") == source.count("![") == 1
        assert source.index("An author's note") < source.index("A corrected example.")
        assert "One example." not in source


@pytest.mark.parametrize(
    "change",
    [
        "remove-svg",
        "extra-svg",
        "remove-png",
        "extra-png",
        "stale-svg",
        "stale-module",
        "duplicate-id",
        "duplicate-anchor",
        "missing-anchor",
        "code-anchor",
        "duplicate-cell-id",
        "wrong-cell",
        "duplicate-placement",
        "extra-unmarked-image",
        "duplicate-attachment-reference",
        "orphan-primary-attachment",
        "corrupt-attachment",
        "orphan-attachment",
        "changed-offline-code",
    ],
)
def test_integrity_check_rejects_damaged_figures(project, change):
    assets = project / figures.ASSETS
    lessons_path = assets / "lessons.json"
    lessons = json.loads(lessons_path.read_text())
    if change.startswith("remove-"):
        (assets / ("demo." + change.removeprefix("remove-"))).unlink()
    elif change.startswith("extra-") and change != "extra-unmarked-image":
        (assets / ("orphan." + change.removeprefix("extra-"))).write_bytes(b"orphan")
    elif change == "stale-svg":
        with (assets / "demo.svg").open("a") as stream:
            stream.write("\n")
    elif change == "stale-module":
        (project / "model.py").write_text("value = 2\n")
    elif change in {"duplicate-id", "duplicate-anchor", "missing-anchor", "code-anchor"}:
        if change == "duplicate-id":
            lessons.append(dict(lessons[0], anchor="elsewhere"))
        elif change == "duplicate-anchor":
            (assets / "two.svg").write_bytes((assets / "demo.svg").read_bytes())
            (assets / "two.png").write_bytes((assets / "demo.png").read_bytes())
            lessons.append(dict(lessons[0], id="two"))
        else:
            lessons[0]["anchor"] = "absent" if change == "missing-anchor" else "code"
        write_json(lessons_path, lessons)
    else:
        primary = change in {
            "duplicate-cell-id",
            "wrong-cell",
            "duplicate-placement",
            "extra-unmarked-image",
            "duplicate-attachment-reference",
            "orphan-primary-attachment",
        }
        path = project / (figures.PRIMARY if primary else figures.OFFLINE)
        notebook = json.loads(path.read_text())
        lesson, code = notebook["cells"]
        if change == "duplicate-cell-id":
            code["id"] = "lesson"
        elif change == "wrong-cell":
            notebook["cells"].append(dict(lesson, id="elsewhere"))
            lesson["source"] = ["Teaching text."]
        elif change == "duplicate-placement":
            lesson["source"] *= 2
        elif change == "extra-unmarked-image":
            lesson["source"].append("\n![extra](assets/architecture/also.png)")
        elif change == "duplicate-attachment-reference":
            lesson["source"].append("\n![duplicate](attachment:demo.png)")
        elif change == "orphan-primary-attachment":
            lesson["attachments"] = {"unplaced.png": {"image/png": "AA=="}}
        elif change == "corrupt-attachment":
            lesson["attachments"]["demo.png"]["image/png"] = "AA=="
        elif change == "orphan-attachment":
            lesson["attachments"]["orphan.png"] = {"image/png": "AA=="}
        else:
            code["source"] = ["print(2)"]
        write_json(path, notebook)
        if change in {"duplicate-attachment-reference", "orphan-primary-attachment"}:
            # A rebuild must refuse misplaced links/attachments even before comparing editions.
            with pytest.raises(ValueError, match="attachment"):
                figures.outputs(project, render=False)
            return
    with pytest.raises((ValueError, FileNotFoundError)):
        figures.check(project, render=False)
