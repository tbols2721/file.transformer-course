"""Checks of the moving pictures under prereq/viz/ (see prereq/viz/README.md).

What is checked here: the Node tests of the calculations and of every page script; each page's structure, its
link to a lesson and the lesson's link back; the Python program each page shows, run and compared exactly; the
gallery's list. What cannot be checked here: how a picture looks. That is recorded by hand.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VIZ = ROOT / "prereq" / "viz"
PAGES = sorted((VIZ / "pages").glob("*.html"))
NODE = shutil.which("node")
ALLOWED_URL = "https://cdn.jsdelivr.net/npm/three@"


def _ids(paths):
    return [p.stem for p in paths]


def test_there_are_pages():
    assert len(PAGES) >= 2
    for name in ("lib/viz.css", "lib/viz2d.js", "lib/viz3d.js", "lib/mathx.js", "index.html", "README.md"):
        assert (VIZ / name).is_file(), name


@pytest.mark.skipif(NODE is None, reason="node is not installed; the JavaScript tests need it")
def test_node_tests_pass():
    done = subprocess.run([NODE, "--test", str(VIZ / "test")], cwd=ROOT, capture_output=True, text=True, timeout=300)
    tail = "\n".join(done.stdout.splitlines()[-25:])
    assert done.returncode == 0, tail
    assert re.search(r"^# fail 0$", done.stdout, re.M), tail


@pytest.mark.skipif(NODE is None, reason="node is not installed; the syntax check needs it")
def test_every_script_parses():
    for js in sorted(list((VIZ / "lib").glob("*.js")) + list((VIZ / "pages").glob("*.js"))):
        done = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, f"{js.name}: {done.stderr[-400:]}"


@pytest.mark.parametrize("page", PAGES, ids=_ids(PAGES))
def test_page_structure(page):
    text = page.read_text(encoding="utf-8")
    meta = dict(re.findall(r'<meta name="viz:([a-z-]+)" content="([^"]*)">', text))
    for key in ("lesson", "lesson-path", "unit", "kind", "idea"):
        assert meta.get(key), f"{page.name}: meta viz:{key}"
    lesson = ROOT / meta["lesson-path"]
    assert lesson.is_file(), f"{page.name}: lesson {meta['lesson-path']} does not exist"
    assert page.stem.startswith(meta["lesson"] + "_"), f"{page.name}: the file name starts with the lesson identifier"
    # the page's own script, and the shared ones, by relative path
    sources = re.findall(r'<script src="([^"]+)"></script>', text)
    assert f"{page.stem}.js" in sources, f"{page.name}: loads {page.stem}.js"
    assert "../lib/mathx.js" in sources and "../lib/viz2d.js" in sources
    for src in sources:
        assert (page.parent / src).resolve().is_file(), f"{page.name}: {src} does not exist"
    if meta["kind"] == "3d":
        assert "../lib/viz3d.js" in sources and 'id="stage3d"' in text
    else:
        assert '<canvas id="stage">' in text
    for needed in ('id="steps"', 'id="controls"', 'id="predict"', 'id="readouts"', 'id="py"', 'href="../lib/viz.css"', 'href="../index.html"'):
        assert needed in text, f"{page.name}: {needed}"
    # nothing is fetched from the network by a page (three.js is loaded by lib/viz3d.js alone)
    script = (page.parent / f"{page.stem}.js").read_text(encoding="utf-8")
    for body, name in ((text, page.name), (script, page.stem + ".js")):
        assert not re.search(r"https?://", body), f"{name}: no web addresses in a page"
        assert "fetch(" not in body and "XMLHttpRequest" not in body and "import(" not in body, name
    # the lesson links back to the page
    back = f"viz/pages/{page.name}"
    assert back in lesson.read_text(encoding="utf-8"), f"{meta['lesson-path']} must link to {back} in a paragraph that begins **Moving picture.**"


@pytest.mark.parametrize("page", PAGES, ids=_ids(PAGES))
def test_python_check_reproduces(page):
    text = page.read_text(encoding="utf-8")
    block = re.search(r'<script type="application/json" id="py-check">(.*?)</script>', text, re.S)
    assert block, f"{page.name}: needs a py-check block"
    data = json.loads(block.group(1))
    assert set(data) == {"code", "out"} and 3 <= len(data["code"].splitlines()) <= 25
    done = subprocess.run([sys.executable, "-I", "-c", data["code"]], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-400:]
    assert done.stdout.rstrip("\n") == data["out"], f"{page.name}: the program printed {done.stdout!r}"


def test_only_the_3d_loader_names_a_web_address():
    for js in sorted((VIZ / "lib").glob("*.js")):
        urls = re.findall(r"https?://[^\s'\"]+", js.read_text(encoding="utf-8"))
        if js.name == "viz3d.js":
            assert urls and all(u.startswith(ALLOWED_URL) for u in urls), urls
        else:
            assert not urls, f"{js.name}: {urls}"


def test_gallery_list_is_current():
    done = subprocess.run([sys.executable, str(ROOT / "code/prereq_steps/make_viz_index.py"), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stdout + done.stderr
