"""Checks of download_all_papers.py (repository root) and of its list, paper/download_list.tsv.

No test here asks a host outside this machine. The download tests talk to a small web server that the test
starts on 127.0.0.1; for that they switch off the program's https-only rule and its pauses.
"""
from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "download_all_papers.py"
LIST = ROOT / "paper/download_list.tsv"
HEADER = "path\turl\tsha256\tbytes\tpages\tpinned\ttitle\tnote\n"


def load():
    spec = importlib.util.spec_from_file_location("download_all_papers", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dap(monkeypatch):
    module = load()
    monkeypatch.setattr(module, "REQUIRE_HTTPS", False)
    for name in ("ARXIV_GAP", "OTHER_GAP", "LOAD_PAUSE", "NETWORK_PAUSE"):
        monkeypatch.setattr(module, name, 0.0)
    monkeypatch.delenv(module.CONTACT_VARIABLE, raising=False)
    return module


def tiny_pdf(mark: str) -> bytes:
    """A one-page PDF with a correct cross-reference table; `mark` makes its bytes differ."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>"]
    out = b"%PDF-1.4\n% " + mark.encode() + b"\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, start)
    return out


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Site:
    """A web server on this machine. `pages` maps a path to (status, body) or to a list of such replies."""

    def __init__(self):
        self.pages: dict[str, object] = {}
        self.hits: list[str] = []
        self.agents: list[str] = []
        site = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                site.hits.append(self.path)
                site.agents.append(self.headers.get("User-Agent", ""))
                reply = site.pages.get(self.path, (404, b"no such page"))
                if isinstance(reply, list):
                    reply = reply.pop(0) if len(reply) > 1 else reply[0]
                status, body = reply
                self.send_response(status)
                if status in (301, 302):
                    self.send_header("Location", body.decode())
                    body = b""
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def site():
    s = Site()
    yield s
    s.close()


def write_list(tmp_path: Path, rows: list[tuple]) -> Path:
    """rows: (path, url, sha256, pinned)."""
    target = tmp_path / "list.tsv"
    target.write_text("# a comment line\n" + HEADER + "".join(
        f"{path}\t{url}\t{digest}\t\t\t{pinned}\ta title\t\n" for path, url, digest, pinned in rows))
    return target


def run(dap, tmp_path, rows, *extra):
    out = tmp_path / "out"
    return dap.main(["--root", str(out), "--list-file", str(write_list(tmp_path, rows)), *extra]), out


def leftovers(out: Path) -> list[Path]:
    return [p for p in out.rglob("*") if p.is_file() and p.suffix != ".pdf"]


# ---------------------------------------------------------------------------------------------------------
# The list that is in the repository
# ---------------------------------------------------------------------------------------------------------

def test_the_list_is_well_formed():
    papers = load().read_list(LIST)
    assert len(papers) >= 365
    assert len({p.path for p in papers}) == len(papers)
    for p in papers:
        assert p.url.startswith("https://"), p.path
        assert p.path.startswith("paper/") and p.path.endswith(".pdf")
        assert not p.pinned or p.sha256, p.path


def test_the_list_names_every_pdf_the_shelf_records_name():
    """A paper added to a shelf's manifest or to the tables of paper/README.md needs a line in the list."""
    listed = {p.path for p in load().read_list(LIST)}
    named = set()
    cited = json.loads((ROOT / "paper/10_cited_in_chapters/manifest.json").read_text())
    named |= {w["file"] for w in cited["works"] if w["status"] == "pdf" and w.get("file") and w.get("pdf")}
    courses = json.loads((ROOT / "paper/11_courses_and_books/manifest.json").read_text())
    named |= {f"paper/11_courses_and_books/{a['slug']}.pdf" for e in courses["entries"] for a in e["pdfs"]}
    folder = "paper"
    for line in (ROOT / "paper/README.md").read_text().splitlines():
        heading = re.match(r"## (\d\d_[a-z_]+)/", line)
        if heading:
            folder = "paper/" + heading.group(1)
        elif line.startswith("## The paper"):
            folder = "paper"
        elif line.startswith("## "):
            folder = None
        row = re.match(r"\| `([^`]+\.pdf)`", line)
        if row and folder:
            named.add(folder + "/" + row.group(1).split("/")[-1])
    assert len(named) >= 365
    assert named - listed == set(), "add these to paper/download_list.tsv"
    assert listed - named == set(), "the list names files that no shelf record names"


def test_every_pdf_on_disk_has_the_recorded_size_and_a_sample_has_the_recorded_hash():
    papers = load().read_list(LIST)
    present = [p for p in papers if (ROOT / p.path).is_file() and p.size is not None]
    if not present:
        pytest.skip("this copy of the repository holds no paper PDF")
    for p in present:
        assert (ROOT / p.path).stat().st_size == p.size, p.path
    for p in sorted(present, key=lambda p: p.size)[:12]:
        assert sha((ROOT / p.path).read_bytes()) == p.sha256, p.path


def test_every_tracked_pdf_is_in_the_list_with_its_hash():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "paper"], capture_output=True, text=True,
                             check=True).stdout.split("\n")
    tracked = {t for t in tracked if t.endswith(".pdf")}
    with_hash = {p.path for p in load().read_list(LIST) if p.sha256 and p.size is not None}
    assert tracked - with_hash == set()


def test_the_program_sends_no_personal_detail_unless_asked(dap, monkeypatch):
    assert "@" not in dap.CLIENT and "/home/" not in SCRIPT.read_text()
    assert dap.client_name() == dap.CLIENT
    monkeypatch.setenv(dap.CONTACT_VARIABLE, "someone@example.org\r\nX-Injected: 1")
    assert dap.client_name() == dap.CLIENT + " contact: someone@example.org  X-Injected: 1"


# ---------------------------------------------------------------------------------------------------------
# Reading a list
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path, url, digest, pinned, message", [
    ("../outside.pdf", "https://example.org/a.pdf", "", "no", "inside paper/"),
    ("paper/../x.pdf", "https://example.org/a.pdf", "", "no", "inside paper/"),
    ("/paper/x.pdf", "https://example.org/a.pdf", "", "no", "inside paper/"),
    ("paper/x.txt", "https://example.org/a.pdf", "", "no", "inside paper/"),
    ("paper/x.pdf", "ftp://example.org/a.pdf", "", "no", "https address"),
    ("paper/x.pdf", "https://user@example.org/a.pdf", "", "no", "https address"),
    ("paper/x.pdf", "https://example.org/a.pdf", "abc", "no", "SHA-256"),
    ("paper/x.pdf", "https://example.org/a.pdf", "", "yes", "pinned paper needs"),
    ("paper/x.pdf", "https://example.org/a.pdf", "", "maybe", "yes or no"),
])
def test_a_bad_line_is_refused(dap, tmp_path, capsys, path, url, digest, pinned, message):
    code, out = run(dap, tmp_path, [(path, url, digest, pinned)])
    assert code == 2 and message in capsys.readouterr().err
    assert not out.exists()


def test_a_path_named_twice_is_refused(dap, tmp_path, capsys):
    row = ("paper/x.pdf", "https://example.org/a.pdf", "", "no")
    code, _ = run(dap, tmp_path, [row, row])
    assert code == 2 and "already on line" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------
# Downloading, against the server on this machine
# ---------------------------------------------------------------------------------------------------------

def test_missing_files_are_fetched_checked_and_not_fetched_twice(dap, tmp_path, site, capsys):
    one, two = tiny_pdf("one"), tiny_pdf("two")
    site.pages = {"/one.pdf": (200, one), "/two.pdf": (200, two)}
    rows = [("paper/01_shelf/one.pdf", site.base + "/one.pdf", sha(one), "yes"),
            ("paper/two.pdf", site.base + "/two.pdf", "", "no")]
    code, out = run(dap, tmp_path, rows, "--log", str(tmp_path / "log.tsv"))
    text = capsys.readouterr().out
    assert code == 0 and "Every paper of the list is on disk." in text
    assert (out / "paper/01_shelf/one.pdf").read_bytes() == one
    assert (out / "paper/two.pdf").read_bytes() == two
    assert leftovers(out) == [] and sorted(site.hits) == ["/one.pdf", "/two.pdf"]
    assert set(site.agents) == {dap.CLIENT}
    log = (tmp_path / "log.tsv").read_text().splitlines()
    assert len(log) == 3 and log[1].split("\t")[2] == "downloaded" and sha(one) in log[1]

    code, _ = run(dap, tmp_path, rows)          # the second run asks nobody
    assert code == 0 and len(site.hits) == 2
    assert "2 on disk, 0 to fetch" in capsys.readouterr().out


def test_a_missing_page_and_a_page_that_is_not_a_pdf_are_reported_and_leave_nothing(dap, tmp_path, site, capsys):
    site.pages = {"/human.pdf": (200, b"<html><body>Are you a human?</body></html>")}
    rows = [("paper/gone.pdf", site.base + "/gone.pdf", "", "no"),
            ("paper/human.pdf", site.base + "/human.pdf", "", "no")]
    code, out = run(dap, tmp_path, rows)
    text = capsys.readouterr().out
    assert code == 1 and "HTTP 404" in text and "not a PDF" in text and "2  are NOT on disk" in text
    assert [p for p in out.rglob("*") if p.is_file()] == []
    assert site.hits == ["/gone.pdf", "/human.pdf"]      # neither is asked a second time


def test_a_pinned_paper_accepts_only_the_pinned_file(dap, tmp_path, site, capsys):
    served = tiny_pdf("the new edition")
    site.pages = {"/book.pdf": (200, served)}
    rows = [("paper/book.pdf", site.base + "/book.pdf", sha(tiny_pdf("the pinned edition")), "yes")]
    code, out = run(dap, tmp_path, rows)
    assert code == 1 and "another file than the pinned one" in capsys.readouterr().out
    assert not (out / "paper/book.pdf").exists() and leftovers(out) == []

    code, out = run(dap, tmp_path, rows, "--accept-changed")
    assert code == 0 and (out / "paper/book.pdf").read_bytes() == served
    assert "differ from the recorded copy" in capsys.readouterr().out


def test_a_paper_that_is_not_pinned_keeps_a_newer_valid_file_and_says_so(dap, tmp_path, site, capsys):
    served = tiny_pdf("version 2")
    site.pages = {"/v.pdf": (200, served)}
    rows = [("paper/v.pdf", site.base + "/v.pdf", sha(tiny_pdf("version 1")), "no")]
    code, out = run(dap, tmp_path, rows)
    text = capsys.readouterr().out
    assert code == 0 and (out / "paper/v.pdf").read_bytes() == served
    assert "differs from the recorded copy" in text and "paper/v.pdf" in text.split("differ from the recorded copy")[-1]


def test_a_refusal_for_load_is_retried_and_other_refusals_are_not(dap, tmp_path, site, capsys):
    body = tiny_pdf("after a pause")
    site.pages = {"/busy.pdf": [(503, b"busy"), (200, body)], "/forbidden.pdf": (403, b"no")}
    rows = [("paper/busy.pdf", site.base + "/busy.pdf", "", "no"),
            ("paper/forbidden.pdf", site.base + "/forbidden.pdf", "", "no")]
    code, out = run(dap, tmp_path, rows)
    assert code == 1 and (out / "paper/busy.pdf").read_bytes() == body
    assert site.hits == ["/busy.pdf", "/busy.pdf", "/forbidden.pdf"]
    assert "HTTP 403" in capsys.readouterr().out


def test_two_papers_with_one_address_cost_one_request(dap, tmp_path, site, capsys):
    body = tiny_pdf("shared")
    site.pages = {"/notes.pdf": (200, body)}
    rows = [("paper/10_cited/notes.pdf", site.base + "/notes.pdf", "", "no"),
            ("paper/11_courses/notes.pdf", site.base + "/notes.pdf", "", "no")]
    code, out = run(dap, tmp_path, rows)
    assert code == 0 and site.hits == ["/notes.pdf"]
    assert (out / "paper/11_courses/notes.pdf").read_bytes() == body
    assert "copied from a file with the same address" in capsys.readouterr().out


def test_an_address_that_failed_is_not_asked_again_for_a_second_paper(dap, tmp_path, site, capsys):
    rows = [("paper/10_cited/notes.pdf", site.base + "/gone.pdf", "", "no"),
            ("paper/11_courses/notes.pdf", site.base + "/gone.pdf", "", "no")]
    code, _ = run(dap, tmp_path, rows)
    assert code == 1 and site.hits == ["/gone.pdf"]
    assert "not asked a second time: HTTP 404" in capsys.readouterr().out


def test_a_host_that_does_not_accept_the_connection_is_reported(dap, tmp_path, capsys, monkeypatch):
    import socket
    with socket.socket() as probe:              # a port on this machine that nothing listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    waits = []
    monkeypatch.setattr(dap.time, "sleep", waits.append)
    code, out = run(dap, tmp_path, [("paper/x.pdf", f"http://127.0.0.1:{port}/x.pdf", "", "no")])
    assert code == 1 and "ConnectionRefusedError" in capsys.readouterr().out
    assert len(waits) == dap.NETWORK_ATTEMPTS - 1          # one pause between the two tries
    assert [p for p in out.rglob("*") if p.is_file()] == []


def test_plain_http_and_a_redirect_to_plain_http_are_refused(dap, tmp_path, site, capsys, monkeypatch):
    site.pages = {"/a.pdf": (200, tiny_pdf("a")), "/moved.pdf": (302, (site.base + "/a.pdf").encode())}
    monkeypatch.setattr(dap, "REQUIRE_HTTPS", True)
    code, out = run(dap, tmp_path, [("paper/a.pdf", site.base + "/a.pdf", "", "no")])
    assert code == 1 and site.hits == [] and "not https; not asked" in capsys.readouterr().out
    # the redirect rule, with the first request allowed through
    part = tmp_path / "x.part"
    monkeypatch.setattr(dap, "REQUIRE_HTTPS", False)
    assert dap.fetch(site.base + "/moved.pdf", part, dap.Pacer()) == (site.base + "/a.pdf", "")
    opener_rule = dap._NoPlainHttpRedirect()
    monkeypatch.setattr(dap, "REQUIRE_HTTPS", True)
    with pytest.raises(dap._Refused):
        opener_rule.redirect_request(None, None, 302, "Found", {}, site.base + "/a.pdf")


def test_a_file_on_disk_is_never_overwritten_and_an_unreadable_one_is_reported(dap, tmp_path, site, capsys):
    site.pages = {"/x.pdf": (200, tiny_pdf("from the host"))}
    rows = [("paper/x.pdf", site.base + "/x.pdf", "", "no")]
    target = tmp_path / "out/paper/x.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"this is not a PDF")
    code, _ = run(dap, tmp_path, rows)
    assert code == 1 and site.hits == [] and target.read_bytes() == b"this is not a PDF"
    assert "Delete it and run again" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------
# The modes without network
# ---------------------------------------------------------------------------------------------------------

def test_check_list_and_dry_run_ask_nobody(dap, tmp_path, site, capsys):
    same, other = tiny_pdf("same"), tiny_pdf("other")
    rows = [("paper/same.pdf", site.base + "/same.pdf", sha(same), "no"),
            ("paper/changed.pdf", site.base + "/changed.pdf", sha(same), "no"),
            ("paper/missing.pdf", site.base + "/missing.pdf", "", "no")]
    out = tmp_path / "out/paper"
    out.mkdir(parents=True)
    (out / "same.pdf").write_bytes(same)
    (out / "changed.pdf").write_bytes(other)

    code, _ = run(dap, tmp_path, rows, "--check")
    text = capsys.readouterr().out
    assert code == 1 and "1 are the recorded copy, 1 differ from it" in text and "1 are missing" in text
    code, _ = run(dap, tmp_path, rows, "--check", "--only", "same", "--only", "changed")
    assert code == 0                            # a valid PDF that differs and is not pinned is a notice
    capsys.readouterr()

    code, _ = run(dap, tmp_path, rows, "--list")
    text = capsys.readouterr().out
    assert code == 0 and "missing  paper/missing.pdf" in text and "3 papers, 2 on disk" in text

    code, _ = run(dap, tmp_path, rows, "--dry-run")
    text = capsys.readouterr().out
    assert code == 0 and "would fetch paper/missing.pdf" in text and "Nothing was requested." in text
    assert site.hits == [] and not (out / "missing.pdf").exists()


def test_the_program_runs_from_another_folder_and_explains_itself(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), "--list", "--only", "attention_is_all_you_need"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "paper/attention_is_all_you_need_1706.03762.pdf" in result.stdout
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=tmp_path, capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0 and "--dry-run" in result.stdout and "--check" in result.stdout
