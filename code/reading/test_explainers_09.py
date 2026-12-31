"""Offline coverage, format, and navigation checks for the research-craft shelf."""

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "craft_download_manifest", ROOT / "paper/download_papers.py"
)
DOWNLOAD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DOWNLOAD
SPEC.loader.exec_module(DOWNLOAD)
PAPERS = [p for p in DOWNLOAD.MANIFEST if p.folder == "09_research_craft"]
EXPLAINERS = ROOT / "paper/explainers"
HEADINGS = [
    "The problem (what was broken before)",
    "The key idea, in plain words",
    "The method, step by step",
    "What they measured (and what they did not)",
    "What to take away",
    "Where it connects",
    "Questions to ask yourself",
    "One thing to try",
]


def explainer_name(paper):
    match = re.search(r"explainer: (\S+\.md)", paper.note)
    assert match, f"Missing explainer mapping: {paper.slug}"
    return match[1]


def test_craft_manifest_and_index_coverage():
    assert len(PAPERS) >= 43
    assert sum(p.pdf for p in PAPERS) == 42
    assert sum(p.star == "★" for p in PAPERS) == 10
    names = [explainer_name(p) for p in PAPERS]
    assert len(names) == len(set(names))
    index = (EXPLAINERS / "_index_09.md").read_text()
    readme = (ROOT / "paper/README.md").read_text()
    preface = index.split("## How to read this section: a research-craft curriculum in four themes\n\n")[1].split("\n\n## Suggested order")[0]
    assert preface.strip()
    for paper, name in zip(PAPERS, names):
        assert f"]({name})" in index
        assert f"](explainers/{name})" in readme
        if paper.pdf:
            assert f"../09_research_craft/{paper.filename}" in index
            assert f"09_research_craft/{paper.filename}" in readme
        else:
            assert paper.url in index and paper.url in readme


@pytest.mark.parametrize("paper", PAPERS, ids=lambda p: p.slug)
def test_craft_explainer_format(paper):
    path = EXPLAINERS / explainer_name(paper)
    text = path.read_text()
    lines = text.splitlines()
    assert lines[0] == f"# {paper.title}"
    assert lines[1].startswith(f"**{paper.authors}, ")
    if paper.pdf:
        assert f"`paper/09_research_craft/{paper.filename}`" in lines[1]
    else:
        assert "web only" in lines[1]
    assert re.fullmatch(
        r"\*\*Read this when you reach:\*\* \[.+\]\(.+\.md\) · "
        r"\*\*Difficulty:\*\* [1-5]/5 · \*\*Time:\*\* ~\d+ min",
        lines[2],
    )
    assert_required_explainer_headings(text)
    for heading in HEADINGS:
        body = text.split("## " + heading + "\n", 1)[1].split("\n## ", 1)[0]
        assert body.strip(), heading
    assert not re.search(r"\b(the owner|this assignment|executor)\b", text, re.I)
    assert not any(ord(c) < 32 and c not in "\n\t" for c in text)
    connections = text.split("## Where it connects\n")[1].split("\n## ")[0]
    assert len(re.findall(r"\[[^\]]+\]\([^)]+\.md\)", connections)) >= 2
    for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
        parsed = urlsplit(target)
        if not parsed.scheme:
            assert (path.parent / unquote(parsed.path)).exists(), (path, target)


def test_one_page_pdf_is_valid_but_empty_document_is_not(tmp_path, monkeypatch):
    path = tmp_path / "essay.pdf"
    path.write_bytes(b"%PDF-1.4\n" + b" " * 10000)
    monkeypatch.setattr(DOWNLOAD, "run", lambda cmd: (0, "Pages: 1\nTitle: Short essay\n"))
    assert DOWNLOAD.verify_pdf(path).ok
    monkeypatch.setattr(DOWNLOAD, "run", lambda cmd: (0, "Pages: 0\nTitle: Short essay\n"))
    assert not DOWNLOAD.verify_pdf(path).ok


def test_image_only_title_requires_matching_pinned_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(DOWNLOAD, "HERE", tmp_path)
    paper = DOWNLOAD.Paper("09_research_craft", "scan", title="Inspected scan")
    paper.path.parent.mkdir()
    data = b"%PDF-1.4\n" + b" " * 10000
    paper.path.write_bytes(data)
    paper.scan_sha256 = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(DOWNLOAD, "MANIFEST", [paper])
    monkeypatch.setattr(
        DOWNLOAD, "run",
        lambda cmd: (0, "Pages: 4\n") if cmd[0] == "pdfinfo" else (0, ""),
    )
    assert DOWNLOAD.verify_pdf(paper.path).ok
    paper.path.write_bytes(data + b"changed")
    assert not DOWNLOAD.verify_pdf(paper.path).ok


def assert_required_explainer_headings(text):
    headings = re.findall(r"^## (.+)$", text, re.M)
    # Keep the required rhetorical jobs and their order; permit extra explanation.
    assert [heading for heading in headings if heading in HEADINGS] == HEADINGS


@pytest.mark.parametrize("change", ["extra", "missing", "duplicate", "reorder"])
def test_required_explainer_jobs_allow_extra_headings_but_reject_missing_jobs(change):
    headings = list(HEADINGS)
    if change == "extra":
        headings.insert(1, "An additional worked explanation")
    elif change == "missing":
        headings.pop(1)
    elif change == "duplicate":
        headings.append(headings[0])
    else:
        headings[0], headings[1] = headings[1], headings[0]
    text = "\n".join("## " + heading + "\nBody." for heading in headings)
    if change == "extra":
        assert_required_explainer_headings(text)
    else:
        with pytest.raises(AssertionError):
            assert_required_explainer_headings(text)
