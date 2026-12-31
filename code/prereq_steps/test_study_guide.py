"""prereq/STUDY_GUIDE.md is generated; it must be current and every lesson must be on it exactly once."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "prereq" / "STUDY_GUIDE.md"


def test_study_guide_is_current():
    done = subprocess.run([sys.executable, str(ROOT / "code/prereq_steps/make_study_guide.py"), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stdout + done.stderr


def test_every_link_on_the_page_resolves():
    text = GUIDE.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text)
    assert len(targets) > 200
    missing = [t for t in targets if not t.startswith("http") and not (GUIDE.parent / t).exists()]
    assert not missing, missing[:10]


def test_calculus_is_reached_and_finished():
    text = GUIDE.read_text(encoding="utf-8")
    start, end = text.index("You have reached calculus"), text.index("Calculus is done")
    between = text[start:end]
    for n in range(37, 51):
        assert f"| {n:03d} |" in between, n
