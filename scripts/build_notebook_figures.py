"""Build the GitHub and standalone notebooks from editable SVGs and a lesson inventory."""

import argparse
import base64
import copy
import hashlib
import json
import re
import struct
import tempfile
import xml.etree.ElementTree as ET
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("notebooks/assets/architecture")
PRIMARY = Path("notebooks/diffusion_planner_walkthrough.ipynb")
OFFLINE = PRIMARY.with_stem(PRIMARY.stem + "_offline")
MANIFEST = ASSETS / "manifest.json"
WIDTH = 1200
SIZE_LIMIT = 2_000_000
FONT_PACKAGES = {
    "rinoh-typeface-dejavusans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    "rinoh-typeface-dejavusansmono": ("DejaVuSansMono.ttf",),
}
# Match only the image and its single-line caption. Refuse to remove ambiguous/edited blocks.
BLOCK = re.compile(
    r"(?:\n\n)?^<!-- figure:([a-z][a-z0-9-]*) -->\n\n!\[[^\n]*\]\([^\n]+\)\n\n"
    r"\*[^\n]+\*\n\n<!-- /figure:\1 -->$",
    re.MULTILINE,
)
UNMANAGED_IMAGE = re.compile(
    r"!\[(?:\\.|[^\]\n])*\]\(\s*<?(?:\./)*assets/architecture/"
    r"|<img\b[^>]*?\bsrc\s*=\s*[\"'](?:\./)*assets/architecture/",
    re.IGNORECASE,
)


def json_bytes(value, indent=2):
    return (json.dumps(value, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_assets(root, ids, suffix, *, allow_missing=False):
    actual = {path.stem for path in (root / ASSETS).glob(f"*{suffix}")}
    missing = set() if allow_missing else ids - actual
    extra = actual - ids
    if missing or extra:
        raise ValueError(f"{suffix} assets: missing {sorted(missing)}, orphaned {sorted(extra)}")


def lessons_from(root):
    lessons = read_json(root / ASSETS / "lessons.json")
    if not isinstance(lessons, list) or not lessons:
        raise ValueError("lessons.json must be a nonempty list")
    for lesson in lessons:
        for key in ("id", "anchor", "alt", "caption"):
            value = lesson.get(key)
            if not isinstance(value, str) or not value.strip() or value.splitlines() != [value]:
                raise ValueError(f"expected nonempty, single-line {key} in {lesson!r}")
        if not re.fullmatch(r"[a-z][a-z0-9-]*", lesson["id"]):
            raise ValueError(f"invalid figure ID {lesson['id']!r}")
        sources = lesson.get("sources")
        if (
            not isinstance(sources, list)
            or not sources
            or not all(isinstance(s, str) for s in sources)
        ):
            raise ValueError(f"{lesson['id']} needs a list of source paths")
        for name in sources:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or not (root / path).is_file():
                raise ValueError(f"{lesson['id']}: missing or non-project source {name!r}")
            if path in {PRIMARY, OFFLINE, MANIFEST}:
                raise ValueError(f"{lesson['id']}: generated file {name!r} cannot be a source")
    for key in ("id", "anchor"):
        if len({row[key] for row in lessons}) != len(lessons):
            raise ValueError(f"duplicate figure {key} in lessons.json")
    return lessons


def renderer():
    """Load exactly the wheel-provided fonts, even on hosts with their own DejaVu installation."""
    import resvg_py

    font_paths = []
    fonts = []
    for package, names in FONT_PACKAGES.items():
        wheel = distribution(package)
        for name in names:
            font = Path(wheel.locate_file(f"{package.replace('-', '_')}/{name}"))
            font_paths.append(str(font))
            fonts.append(
                {
                    "file": name,
                    "version": "2.37",
                    "package": package,
                    "package_version": wheel.version,
                    "sha256": sha256(font.read_bytes()),
                }
            )

    def to_png(svg):
        return resvg_py.svg_to_bytes(
            svg_string=svg.decode("utf-8"),
            width=WIDTH,
            background="#ffffff",
            skip_system_fonts=True,
            font_files=font_paths,
            font_family="DejaVu Sans",
            sans_serif_family="DejaVu Sans",
            monospace_family="DejaVu Sans Mono",
        )

    provenance = {
        "resvg-py": resvg_py.__version__,
        "resvg": resvg_py.__resvg_version__,
        "width_px": WIDTH,
        "format": "lossless PNG, white background",
        "system_fonts": False,
        "fonts": fonts,
    }
    return to_png, provenance


def figure_block(lesson, destination):
    alt = lesson["alt"].replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    return (
        f"\n\n<!-- figure:{lesson['id']} -->\n\n![{alt}]({destination})"
        f"\n\n*{lesson['caption']}*\n\n<!-- /figure:{lesson['id']} -->"
    )


def set_source(cell, text):
    cell["source"] = text if isinstance(cell["source"], str) else text.splitlines(keepends=True)


def notebook_editions(root, lessons, pngs):
    primary = read_json(root / PRIMARY)
    cells = {cell["id"]: cell for cell in primary["cells"]}
    if len(cells) != len(primary["cells"]):
        raise ValueError("duplicate notebook cell ID")
    for cell in cells.values():
        if cell["cell_type"] != "markdown":
            continue
        source = "".join(cell["source"])
        if cell.get("attachments") or "attachment:" in source:
            raise ValueError(f"unexpected attachment in publication notebook cell {cell['id']}")
        clean = BLOCK.sub("", source)
        if "<!-- figure:" in clean or "<!-- /figure:" in clean or UNMANAGED_IMAGE.search(clean):
            raise ValueError(
                f"unrecognized figure markup in cell {cell['id']}; check image and caption"
            )
        if clean != source:
            set_source(cell, clean)

    offline = copy.deepcopy(primary)
    offline_cells = {cell["id"]: cell for cell in offline["cells"]}
    for lesson in lessons:
        anchor = lesson["anchor"]
        if anchor not in cells or cells[anchor]["cell_type"] != "markdown":
            raise ValueError(f"{lesson['id']}: expected Markdown cell at {anchor!r}")
        filename = lesson["id"] + ".png"
        cell = cells[anchor]
        if filename in cell.get("attachments", {}):
            raise ValueError(
                f"relative preview {filename} also attached to the publication notebook"
            )
        source = "".join(cell["source"])
        set_source(cell, source + figure_block(lesson, f"assets/architecture/{filename}"))
        twin = offline_cells[anchor]
        set_source(twin, source + figure_block(lesson, f"attachment:{filename}"))
        twin.setdefault("attachments", {})[filename] = {
            "image/png": base64.b64encode(pngs[lesson["id"]]).decode("ascii")
        }
    return {PRIMARY: json_bytes(primary, indent=1), OFFLINE: json_bytes(offline, indent=1)}


def outputs(root, *, render):
    """Prepare all outputs before touching either edition. render=False needs only Python."""
    lessons = lessons_from(root)
    ids = {lesson["id"] for lesson in lessons}
    check_assets(root, ids, ".svg")
    check_assets(root, ids, ".png", allow_missing=render)
    if render:
        to_png, provenance = renderer()
    else:
        provenance = read_json(root / MANIFEST)["renderer"]

    entries = []
    pngs = {}
    files = {}
    for lesson in lessons:
        figure_id = lesson["id"]
        svg_path = ASSETS / f"{figure_id}.svg"
        png_path = ASSETS / f"{figure_id}.png"
        svg = (root / svg_path).read_bytes()
        svg_root = ET.fromstring(svg)
        if not any(
            "".join(el.itertext()).strip()
            for el in svg_root.iter("{http://www.w3.org/2000/svg}text")
        ):
            raise ValueError(f"{svg_path} needs editable SVG text")
        png = to_png(svg) if render else (root / png_path).read_bytes()
        if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR" or len(png) < 24:
            raise ValueError(f"invalid PNG preview {png_path}")
        width, height = struct.unpack(">II", png[16:24])
        files[png_path] = pngs[figure_id] = png
        entries.append(
            {
                **lesson,
                "sources": [
                    {"path": name, "sha256": sha256((root / name).read_bytes())}
                    for name in lesson["sources"]
                ],
                "svg": {"path": str(svg_path), "sha256": sha256(svg)},
                "png": {
                    "path": str(png_path),
                    "sha256": sha256(png),
                    "width": width,
                    "height": height,
                },
                "mime_type": "image/png",
            }
        )
    files.update(notebook_editions(root, lessons, pngs))
    files[MANIFEST] = json_bytes(
        {
            "generation": "resvg renders each editable SVG with pinned fonts to a lossless PNG.",
            "install": "python -m pip install --no-deps -r requirements/figures.lock",
            "regenerate": "python scripts/build_notebook_figures.py",
            "check": "python scripts/build_notebook_figures.py --check",
            "renderer": provenance,
            "figures": entries,
        }
    )
    for name, data in files.items():
        if len(data) > SIZE_LIMIT:
            raise ValueError(f"{name} is {len(data):,} bytes; repository limit is {SIZE_LIMIT:,}")
    return files


def write_files(destination, files):
    for name, data in files.items():
        path = destination / name
        if path.exists() and path.read_bytes() == data:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / path.name
            temp.write_bytes(data)
            temp.replace(path)


def check(root, *, render):
    expected = outputs(root, render=render)
    with tempfile.TemporaryDirectory(prefix="planner-figures-") as directory:
        generated = Path(directory)
        write_files(generated, expected)
        stale = [
            str(name)
            for name in expected
            if not (root / name).is_file()
            or (root / name).read_bytes() != (generated / name).read_bytes()
        ]
    if stale:
        raise ValueError(
            f"missing or stale outputs: {', '.join(stale)}; regenerate notebook figures"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="re-render and compare all checked-in bytes"
    )
    mode.add_argument(
        "--output-dir", type=Path, help="write to a separate repository-shaped directory"
    )
    args = parser.parse_args()
    if args.check:
        check(ROOT, render=True)
        print("Figure previews, source hashes, placements, and standalone attachments match.")
    else:
        destination = args.output_dir or ROOT
        files = outputs(ROOT, render=True)
        write_files(destination, files)
        print(f"Built {len(files) - 3} PNG previews and both notebooks under {destination}")


if __name__ == "__main__":
    main()
