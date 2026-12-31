"""Keep the lesson's quoted transcripts in step with the code.

Every ```python block in tutorial/00_aws_terraform_git_enterprise.md is executed (except
blocks marked "# not run") and its output must equal the ```text block that follows it.
A change to the code that alters any quoted output makes this test fail.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lesson_snippets  # noqa: E402

pytestmark = pytest.mark.skipif(not lesson_snippets.LESSON.exists(), reason="lesson file not present")


def _python_blocks():
    text = lesson_snippets.LESSON.read_text()
    return [m.group(2) for m, _ in lesson_snippets.blocks(text)]


def test_every_snippet_output_matches_the_lesson():
    problems = lesson_snippets.check()
    assert not problems, "\n\n".join(problems)


def test_snippets_set_dummy_credentials_before_boto3():
    """A block that imports boto3 must install the dummy AWS environment first."""
    for code in _python_blocks():
        if code.lstrip().startswith("# not run") or "import boto3" not in code:
            continue
        assert "install_dummy_aws_env()" in code, code[:200]
        assert code.index("install_dummy_aws_env()") < code.index("import boto3"), code[:200]


def test_only_marked_blocks_build_a_real_client():
    """make_client() talks to AWS; it may appear only in blocks marked '# not run'."""
    for code in _python_blocks():
        if re.search(r"\bmake_client\(", code):
            assert code.lstrip().startswith("# not run"), code[:200]


def test_lesson_has_the_snippets_it_promises():
    assert len(_python_blocks()) >= 50
