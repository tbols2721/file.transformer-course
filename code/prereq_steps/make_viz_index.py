"""Build the list of moving pictures that the gallery page reads.

Every page under prereq/viz/pages/ describes itself in <meta name="viz:..."> tags. This script collects them,
in course order, into prereq/viz/pages/manifest.js (a classic script, so that the gallery opens from the file
system without a server).

    .venv/bin/python code/prereq_steps/make_viz_index.py            # write the manifest
    .venv/bin/python code/prereq_steps/make_viz_index.py --check    # exit 1 if it is out of date
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIZ = ROOT / "prereq" / "viz"
PAGES = VIZ / "pages"
MANIFEST = PAGES / "manifest.js"
REQUIRED = ("lesson", "lesson-path", "unit", "kind", "idea")
UNITS = ["Foundations", "Algebra", "Linear algebra", "Python", "Calculus", "Probability", "Scientific Python",
         "Deeper linear algebra", "Information and learning", "Machine learning", "Neural networks",
         "Papers rebuilt"]


def read_page(path: Path) -> dict:
    """The title and the viz: meta tags of one page."""
    text = path.read_text(encoding="utf-8")
    title = re.search(r"<title>(.*?)</title>", text, re.S)
    meta = dict(re.findall(r'<meta name="viz:([a-z-]+)" content="([^"]*)">', text))
    missing = [k for k in REQUIRED if k not in meta]
    if title is None or missing:
        raise SystemExit(f"{path.relative_to(ROOT)}: needs a <title> and the meta tags viz:{', viz:'.join(REQUIRED)}; missing {missing}")
    if meta["unit"] not in UNITS:
        raise SystemExit(f"{path.relative_to(ROOT)}: viz:unit must be one of {UNITS}")
    if meta["kind"] not in ("2d", "3d"):
        raise SystemExit(f"{path.relative_to(ROOT)}: viz:kind must be 2d or 3d")
    return {"file": path.name, "title": " ".join(title.group(1).split()), "lesson": meta["lesson"], "lessonPath": meta["lesson-path"],
            "unit": meta["unit"], "kind": meta["kind"], "idea": meta["idea"]}


def pages(only: set[str] | None = None) -> list[dict]:
    """Every page in course order; with `only`, just the pages whose file names are in that set."""
    rows = [read_page(p) for p in sorted(PAGES.glob("*.html")) if only is None or p.name in only]
    return sorted(rows, key=lambda r: (UNITS.index(r["unit"]), r["file"]))


def render(only: set[str] | None = None) -> str:
    body = json.dumps(pages(only), ensure_ascii=False, indent=1)
    return ("// Written by code/prereq_steps/make_viz_index.py from the meta tags of the pages. Do not edit by hand.\n"
            "window.VIZ_UNITS = " + json.dumps(UNITS) + ";\n" "window.VIZ_PAGES = " + body + ";\n")


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        if not MANIFEST.exists() or MANIFEST.read_text(encoding="utf-8") != text:
            print("prereq/viz/pages/manifest.js is out of date; run code/prereq_steps/make_viz_index.py")
            return 1
        print(f"manifest is current: {len(pages())} moving pictures")
        return 0
    MANIFEST.write_text(text, encoding="utf-8")
    print(f"wrote {MANIFEST.relative_to(ROOT)}: {len(pages())} moving pictures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
