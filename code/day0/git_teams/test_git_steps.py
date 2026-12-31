"""Tests for the Git-for-teams lesson: examples, transcripts, readers and team rules.

Every example is rerun in a fresh temporary working directory, with a fake HOME,
a sentinel GIT_CONFIG_GLOBAL file and a private TMPDIR, and its output is compared
with the transcript the lesson quotes. The tests then check that nothing was
written outside the temporary directory and that no Git config file changed.
"""
from __future__ import annotations

import ast
import hashlib
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LESSON = ROOT / "tutorial" / "00_git_for_teams_and_enterprises.md"
TRANSCRIPTS = ROOT / "runs" / "git_teams_20261208" / "transcripts"
sys.path.insert(0, str(HERE))

import git_sandbox  # noqa: E402
import git_steps  # noqa: E402
import team_rules  # noqa: E402

DEMOS = git_steps.demos()


def _lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.rstrip("\n").splitlines()]


# The lesson's transcripts were printed by Git 2.47.3 (its "Labels" paragraph says so). With that
# Git the comparison below is exact. One line differs in older Git: before "Successfully rebased
# and updated refs/heads/<branch>." Git 2.43.0 clears the "Rebasing (n/n)" progress line even
# when stderr is a pipe. It writes "\r" + 80 spaces + "\r" (TERM unset or dumb) or "\r\x1b[K"
# (any other TERM); Git 2.47.3 writes nothing there. Raw bytes from both machines:
# runs/review_20261208/spark-port/*_git_rebase_raw_bytes.txt.
RECORDED_GIT = "2.47.3"
_REBASED = "Successfully rebased and updated refs/heads/"
_CLEAR = "\x1b[K"


def installed_git() -> str:
    return subprocess.run(["git", "--version"], capture_output=True, text=True, check=True).stdout.split()[2]


def without_rebase_clear_line(lines: list[str]) -> list[str]:
    """Drop the clear-line bytes an older Git prints between the last "Rebasing (n/n)" and
    "Successfully rebased ...". Nothing else changes: other blank lines and other text stay."""
    out: list[str] = []
    for line in lines:
        text = line.removeprefix(_CLEAR)
        if text.startswith(_REBASED):
            blanks = 0
            while out[len(out) - blanks - 1:len(out) - blanks] == [""]:
                blanks += 1
            if out[:len(out) - blanks][-1:] and out[len(out) - blanks - 1].startswith("Rebasing ("):
                del out[len(out) - blanks:]
                line = text
        out.append(line)
    return out


def test_rebase_clear_line_rule_removes_only_the_clear_line():
    want = ["$ git rebase main", "Rebasing (1/2)", "Rebasing (2/2)", _REBASED + "feature.", "", "after:"]
    dumb = _lines("$ git rebase main\nRebasing (1/2)\nRebasing (2/2)\n\n" + " " * 80 + "\n" + _REBASED + "feature.\n\nafter:\n")
    ansi = _lines("$ git rebase main\nRebasing (1/2)\nRebasing (2/2)\n\n" + _CLEAR + _REBASED + "feature.\n\nafter:\n")
    assert dumb != want and ansi != want
    assert without_rebase_clear_line(dumb) == without_rebase_clear_line(ansi) == want
    assert without_rebase_clear_line(want) == want
    # It is not a general blank-line filter: these stay different from the recorded lines.
    for wrong in (["$ git rebase main", "Rebasing (1/2)", "Rebasing (2/2)", "", "", "after:"],          # no success line
                  ["$ git rebase main", "", "Rebasing (1/2)", "Rebasing (2/2)", _REBASED + "feature.", "", "after:"],
                  ["$ git rebase main", "Rebasing (1/2)", "Rebasing (2/2)", _REBASED + "feature.", "", "", "after:"],
                  ["$ git rebase main", "Rebasing (1/2)", "Rebasing (2/2)", _REBASED + "main.", "", "after:"],
                  ["$ git status", "", _REBASED + "feature.", "", "after:"]):                         # no progress line before
        assert without_rebase_clear_line(wrong) == wrong != want


def lesson_pairs() -> list[tuple[str, str]]:
    """(python code, the text block that follows it) for every Python fence in the lesson."""
    text = LESSON.read_text()
    pattern = re.compile(r"^```python\n(.*?)^```\n(.*?)^```text\n(.*?)^```", re.M | re.S)
    return [(m.group(1), m.group(3)) for m in pattern.finditer(text)]


@pytest.fixture
def jail(tmp_path):
    """A working directory that only contains a link to the helper modules, plus guards."""
    work = tmp_path / "work"
    (work / "code" / "day0").mkdir(parents=True)
    (work / "code" / "day0" / "git_teams").symlink_to(HERE)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[user]\n\tname = Sentinel\n")
    sentinel = tmp_path / "sentinel.gitconfig"
    sentinel.write_text("[core]\n\tsentinel = true\n")
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    env = dict(os.environ, HOME=str(home), GIT_CONFIG_GLOBAL=str(sentinel), TMPDIR=str(tmpdir),
               PYTHONDONTWRITEBYTECODE="1")
    before = {p: p.read_bytes() for p in (home / ".gitconfig", sentinel)}
    yield work, env
    for path, content in before.items():
        assert path.read_bytes() == content, f"{path} was modified"
    assert sorted(p.name for p in work.iterdir()) == ["code"], "files written into the working directory"
    assert list(tmpdir.iterdir()) == [], "a sandbox was left behind in TMPDIR"
    assert sorted(p.name for p in home.iterdir()) == [".gitconfig"], "files written into HOME"


# ---- the lesson's Python blocks run as written and print what the lesson says ----------
def test_every_demo_is_quoted_in_the_lesson_with_its_transcript():
    pairs = lesson_pairs()
    codes = [code.rstrip("\n") for code, _ in pairs]
    assert len(pairs) == len(DEMOS) == 35
    for name, path in DEMOS.items():
        code = path.read_text().rstrip("\n")
        assert code in codes, f"{path.name} is not quoted verbatim"
        quoted = pairs[codes.index(code)][1]
        assert _lines(quoted) == _lines((TRANSCRIPTS / f"{name}.txt").read_text()), name


@pytest.mark.parametrize("index", range(35))
def test_lesson_python_block_runs_and_matches_its_quoted_output(index, jail):
    work, env = jail
    code, quoted = lesson_pairs()[index]
    proc = subprocess.run([sys.executable, "-c", code], cwd=work, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    printed = _lines(proc.stdout)
    if installed_git() != RECORDED_GIT:
        printed = without_rebase_clear_line(printed)
    assert printed == _lines(quoted)


def test_cli_runs_a_demo_and_lists_all(jail):
    work, env = jail
    out = subprocess.run([sys.executable, str(HERE / "git_steps.py"), "--list"], cwd=work, env=env,
                         capture_output=True, text=True, check=True).stdout
    assert len(out.splitlines()) == 35 and "three-areas" in out
    one = git_steps.run_demo("blob-by-hand", cwd=work, env=env)
    assert one == (TRANSCRIPTS / "blob-by-hand.txt").read_text()


def test_importing_modules_has_no_side_effects(tmp_path):
    env = dict(os.environ, TMPDIR=str(tmp_path))
    proc = subprocess.run([sys.executable, "-c", "import git_sandbox, git_steps, team_rules"],
                          cwd=HERE, env=env, capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout == "" and list(tmp_path.iterdir()) == []


# ---- isolation of the sandbox ------------------------------------------------------------
def test_sandbox_redirects_global_and_system_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    with git_sandbox.Sandbox.create() as box:
        env = box.env()
        assert env["GIT_CONFIG_GLOBAL"] == str(box.global_config)
        assert env["GIT_CONFIG_NOSYSTEM"] == "1"
        assert env["HOME"].startswith(str(box.root))
        assert "GIT_DIR" not in env
        repo = box.init("r")
        repo.git("config", "--global", "user.name", "Inside")
        assert "Inside" in box.global_config.read_text()
        origin = repo.git("config", "--show-origin", "--get", "user.name")
        assert origin.startswith("file:$SANDBOX/global.gitconfig")
        root = box.root
    assert not root.exists()


def test_sandbox_environment_drops_common_directory_without_running_git(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_COMMON_DIR", str(tmp_path / "outside"))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other"))
    # env() is pure: no repository, configuration file or subprocess is created.
    box = git_sandbox.Sandbox(tmp_path / "unused")
    env = box.env()
    assert "GIT_COMMON_DIR" not in env and "GIT_DIR" not in env
    assert env["GIT_CONFIG_GLOBAL"] == str(box.global_config)
    assert not box.root.exists()


@pytest.mark.parametrize("breaking", [False, True])
def test_release_examples_keep_multiline_commit_messages(breaking, capsys):
    """Run the real extraction statements against synthetic Git output, without Git writes."""
    message = "fix(api): rename load to read\n\n"
    message += "BREAKING CHANGE: load() was removed\n" if breaking else "Keep the old alias.\n"
    messages = [message, "docs: explain\n\nA multiline body.\n"]

    def log_output(args, metadata=False):
        fmt = next(arg for arg in args if arg.startswith("--format="))
        full = "%B" in fmt
        records = []
        for i, msg in enumerate(messages):
            body = msg if full else msg.splitlines()[0]
            records.append((f"abc{i}\tAda\t" if metadata else "") + body)
        return ("\0" if "-z" in args else "\n").join(records)

    class FakeRepo:
        def git(self, *args):
            return log_output(args)

    # Restrict execution to extraction/classification, excluding repository setup and writes.
    path = HERE / "examples/b02_commit_messages.py"
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in {"raw", "messages", "level"}
                     for t in n.targets)]
    env = {"repo": FakeRepo(), "last": "v1.4.2", "bump_for": team_rules.bump_for}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    assert env["messages"] == [msg.strip("\n") for msg in messages]
    assert env["level"] == ("major" if breaking else "patch")

    path = ROOT / "notebooks/nb00p_git_for_teams.py"
    tree = ast.parse(path.read_text())
    def assigns(node, name):
        return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name
                                                   for t in node.targets)
    start = next(i for i, n in enumerate(tree.body) if assigns(n, "log"))
    end = next(i for i, n in enumerate(tree.body) if assigns(n, "level"))
    env = {"alice": object(), "LAST_TAG": "v1.4.2", "HEADINGS": {}, "team_rules": team_rules,
           "q": lambda repo, *args: log_output(args, metadata=True)}
    exec(compile(ast.Module(body=tree.body[start:end + 1], type_ignores=[]), str(path), "exec"), env)
    assert env["conventional"] == messages
    assert env["level"] == ("major" if breaking else "patch")


def test_clock_advances_only_for_writing_commands():
    with git_sandbox.Sandbox.create() as box:
        repo = box.init("r")
        repo.commit_file("a", "1\n", "one")
        first = repo.git("rev-parse", "HEAD")
        for _ in range(5):
            repo.git("status")
            repo.git("log")
        assert box.clock == 1
        again = git_sandbox.Sandbox.create()
        try:
            twin = again.init("r")
            twin.commit_file("a", "1\n", "one")
            assert twin.git("rev-parse", "HEAD") == first      # same inputs, same ID
        finally:
            again.remove()


# ---- object IDs, computed by hand and read from .git -----------------------------------------
def test_blob_ids_by_hand_match_git_for_sha1_and_sha256():
    assert git_sandbox.blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert git_sandbox.blob_id(b"hello\n", "sha256") == (
        "2cf8d83d9ee29543b34a87727421fdecb7e3f3a183d337639025de576db9ebb4")
    assert git_sandbox.blob_id(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    with git_sandbox.Sandbox.create() as box:
        for fmt in ("sha1", "sha256"):
            repo = box.init(fmt, f"--object-format={fmt}")
            for data in (b"", b"x", b"line\n" * 100, bytes(range(256))):
                (repo.path / "f").write_bytes(data)
                assert repo.git("hash-object", "f") == git_sandbox.blob_id(data, fmt)


def test_python_readers_agree_with_cat_file():
    with git_sandbox.Sandbox.create() as box:
        repo = box.init("r")
        repo.write("a.txt", "alpha\n")
        repo.write("dir/b.txt", "beta\n")
        repo.git("add", ".")
        repo.git("commit", "-q", "-m", "snap")
        kind, size, body = git_sandbox.read_object(repo, repo.git("rev-parse", "HEAD^{tree}"))
        assert kind == "tree" and size == len(body)
        listed = [line.split() for line in repo.git("ls-tree", "HEAD").splitlines()]
        parsed = git_sandbox.parse_tree(body)
        assert [(m.zfill(6), n, o) for m, n, o in parsed] == [(m, n, o) for m, _t, o, n in listed]
        kind, _, body = git_sandbox.read_object(repo, repo.git("rev-parse", "HEAD"))
        assert kind == "commit" and body.decode().rstrip("\n") == repo.git("cat-file", "-p", "HEAD")
        assert git_sandbox.read_ref(repo, "HEAD") == "ref: refs/heads/main"
        assert git_sandbox.read_ref(repo, "refs/heads/main") == repo.git("rev-parse", "HEAD")
        repo.git("pack-refs", "--all")
        assert git_sandbox.read_ref(repo, "refs/heads/main") == repo.git("rev-parse", "HEAD")


def test_transcripts_show_the_documented_ids_and_shapes():
    t = {name: (TRANSCRIPTS / f"{name}.txt").read_text() for name in DEMOS}
    assert "by hand sha1 : ce013625030ba8dba906f756967f9e9ca394464a" in t["blob-by-hand"]
    assert "git says     : ce013625030ba8dba906f756967f9e9ca394464a" in t["blob-by-hand"]
    assert t["sha256-repo"].count("2cf8d83d9ee29543b34a87727421fdecb7e3f3a183d337639025de576db9ebb4") == 2
    assert "inflated     : b'blob 6\\x00hello\\n'" in t["loose-objects"]
    assert "| notes.txt | draft three\\n | draft two\\n    | draft one\\n |" in t["three-areas"]
    assert "main and feature point at the same commit: True" in t["merge-ff"]
    assert "Fast-forward" in t["merge-ff"]
    assert t["merge-3way"].count("\nparent ") == 2
    assert "ORIG_HEAD keeps the old tip: d6f9ba1" in t["rebase"]
    assert "old feature commits: d6f9ba1 Add b | 510de1b Add a" in t["rebase"]
    assert "new feature commits: 0b15c3b Add b | bf9f898 Add a" in t["rebase"]
    patch = re.search(r"patch-id (\w+) vs (\w+)", t["cherry-pick"])
    assert patch and patch.group(1) == patch.group(2)
    assert "recovered: accuracy=0.91" in t["reflog-rescue"]
    assert "(fetch first)" in t["remotes"] and "[ahead 1, behind 1]" in t["remotes"]
    assert "pre-receive hook declined" in t["hooks"]
    assert "server main is unchanged: ['Start']" in t["hooks"]
    assert "160000 commit 8555255a6e51f9d830af1b16ba13a41d3aae184c\tvendor/tok" in t["submodule"]
    assert "G ada@example.invalid | A signed commit" in t["signing"]
    assert "N | A signed commit, reworded" in t["signing"]


def test_reset_modes_move_three_pointers_as_documented():
    t = (TRANSCRIPTS / "reset-modes.txt").read_text()
    soft, mixed, hard = t.split("after git reset ")[1:]
    assert "| f.txt | v3\\n         | v3\\n           | v2\\n        |" in soft
    assert "| f.txt | v3\\n         | v2\\n           | v2\\n        |" in mixed
    assert "| f.txt | v2\\n         | v2\\n           | v2\\n        |" in hard


def test_merge_methods_graph_shapes():
    t = (TRANSCRIPTS / "merge-methods.txt").read_text()
    merge, squash, rebase = t.split("== ")[1:]
    assert "ancestor of main: True" in merge and "|\\" in merge
    assert "ancestor of main: False" in squash and squash.count("\n* ") == 3   # Start, Docs, one squash commit
    assert "ancestor of main: False" in rebase and "|" not in rebase.split("\n", 1)[1].split("files")[0]
    for part in (merge, squash, rebase):
        assert "files on main: ['app.py', 'docs.md', 'f1.py', 'f2.py', 'f3.py']" in part


def test_conflict_is_produced_and_resolved():
    t = (TRANSCRIPTS / "conflict.txt").read_text()
    for marker in ("<<<<<<< HEAD\nlr=0.3\n=======\nlr=0.01\n>>>>>>> alice", "UU train.cfg",
                   "CONFLICT (content): Merge conflict in train.cfg"):
        assert marker in t
    stages = re.findall(r"^100644 \w{40} ([123])\ttrain.cfg$", t, re.M)
    assert stages == ["1", "2", "3"]
    assert re.search(r"\*   \w{7} Merge branch 'alice' \(HEAD -> main\)", t)


def test_gitignore_verdicts():
    t = (TRANSCRIPTS / "gitignore.txt").read_text()
    verdicts = dict(re.findall(r"^(\S+)\s+(IGNORED|kept)\b", t, re.M))
    assert verdicts == {"train.log": "IGNORED", "data/keep.log": "kept", "scratch/a.txt": "IGNORED",
                        "model.pt": "IGNORED", "tiny.pt": "kept", "weights/tiny.pt": "IGNORED",
                        "build/out.o": "IGNORED", "src/build/out.o": "kept", "src/app.py": "kept"}


def test_bisect_finds_the_planted_commit():
    t = (TRANSCRIPTS / "bisect.txt").read_text()
    assert "found 3198d93; planted culprit 3198d93; same: True" in t


def test_bisect_experiment_is_logarithmic_and_always_correct():
    rows = git_steps.bisect_experiment([4, 8])
    assert all(r["correct"] for r in rows)
    for n in (4, 8):
        tests = [r["tests"] for r in rows if r["commits"] == n]
        assert len(tests) == n - 1
        assert max(tests) == math.ceil(math.log2(n - 1))
        assert max(tests) - min(tests) <= 1
    saved_csv = (ROOT / "runs/git_teams_20261208/bisect_experiment.csv").read_text().splitlines()[1:]
    saved8 = [line for line in saved_csv if line.startswith("8,")]
    assert saved8 == [f"8,{r['culprit']},{r['tests']},{r['correct']}" for r in rows if r["commits"] == 8]
    saved = (ROOT / "runs/git_teams_20261208/bisect_experiment.txt").read_text()
    assert "     64         63          5        5.98          6                     6  True" in saved
    with pytest.raises(ValueError):
        git_steps.bisect_experiment([1])


# ---- CODEOWNERS -----------------------------------------------------------------------------
GITHUB_EXAMPLE = """\
# This is a comment.
*       @global-owner1 @global-owner2
*.js    @js-owner #This is an inline comment.
*.go docs@example.com
*.txt @octo-org/octocats
/build/logs/ @doctocat
docs/*  docs@example.com
apps/ @octocat
/docs/ @doctocat
/scripts/ @doctocat @octocat
**/logs @octocat
/apps/ @octocat
/apps/github
"""


def owners(path, text=GITHUB_EXAMPLE):
    return team_rules.owners_for(path, text)[0]


def test_codeowners_documented_examples():
    assert owners("README.md") == ("@global-owner1", "@global-owner2")
    assert owners("src/app.js") == ("@js-owner",)            # inline comment ignored
    assert owners("cmd/main.go") == ("docs@example.com",)
    assert owners("build/logs/x.log") == ("@octocat",)         # **/logs is later than /build/logs/
    assert owners("deeply/nested/logs/a.txt") == ("@octocat",)
    assert owners("scripts/run.sh") == ("@doctocat", "@octocat")
    assert owners("apps/github/index.md") == ()                 # last rule, no owners
    assert owners("apps/web/index.md") == ("@octocat",)


def test_codeowners_docs_star_matches_direct_children_only():
    rules = "* @all\ndocs/* @writers\n"
    assert owners("docs/getting-started.md", rules) == ("@writers",)
    assert owners("docs/build-app/troubleshooting.md", rules) == ("@all",)
    assert owners("src/docs/x.md", rules) == ("@all",)        # an inner slash anchors the pattern


def test_codeowners_last_match_wins_and_anchoring():
    assert owners("infra/main.tf", "/infra/ @sre\n* @platform\n") == ("@platform",)
    assert owners("infra/main.tf", "* @platform\n/infra/ @sre\n") == ("@sre",)
    assert owners("src/infra/main.tf", "* @platform\n/infra/ @sre\n") == ("@platform",)
    assert owners("src/apps/x.py", "* @p\napps/ @a\n") == ("@a",)
    assert owners("Docs/a.md", "* @p\n/docs/ @d\n") == ("@p",)   # case-sensitive
    assert team_rules.owners_for("x", "") == ((), None)


@pytest.mark.parametrize("bad", ["!secret.txt @a", "file[0-9].txt @a", "\\#notes @a"])
def test_codeowners_rejects_unsupported_syntax(bad):
    with pytest.raises(ValueError):
        team_rules.parse_codeowners(bad)


def test_codeowners_transcript_resolves_reviewers():
    t = (TRANSCRIPTS / "codeowners.txt").read_text()
    assert "infra/scripts/plan.py        line 4: @acme/sre" in t
    assert "docs/api/auth.md             line 2: @acme/platform" in t
    assert "-> ['@acme/python-reviewers', '@acme/security', '@acme/sre']" in t


# ---- commit messages and versions ------------------------------------------------------------
def test_conventional_commits_and_bumps():
    p = team_rules.parse_commit_message
    assert p("feat(api)!: drop v1")["breaking"] is True
    assert p("fix: x\n\nBREAKING CHANGE: renamed")["breaking"] is True
    assert p("docs: explain")["type"] == "docs"
    for bad in ("Updated stuff", "feat:no space", "fix: x\nbody without blank line", ""):
        with pytest.raises(ValueError):
            p(bad)
    assert team_rules.bump_for(["docs: a", "fix: b"]) == "patch"
    assert team_rules.bump_for(["fix: b", "feat: c"]) == "minor"
    assert team_rules.bump_for(["fix: a", "docs: b", "fix(io)!: rename"]) == "major"
    assert team_rules.bump_for(["docs: a"]) is None
    assert team_rules.bump("2.3.1", "major") == "3.0.0"
    assert team_rules.bump("1.4.2", "minor") == "1.5.0"
    assert team_rules.bump("0.9.9", "patch") == "0.9.10"


def test_semver_precedence():
    tags = ["2.0.0", "2.0.0-beta.10", "2.0.0-alpha", "2.0.0-beta.2", "1.10.0", "1.2.0"]
    assert sorted(tags, key=team_rules.version_key) == [
        "1.2.0", "1.10.0", "2.0.0-alpha", "2.0.0-beta.2", "2.0.0-beta.10", "2.0.0"]
    with pytest.raises(ValueError):
        team_rules.parse_version("1.02.0")


# ---- the Build artefact check ------------------------------------------------------------------
def test_check_build_fails_then_passes(tmp_path):
    folder = tmp_path / "team_policy"
    assert git_steps.check_build(folder)                     # fresh clone: missing files
    folder.mkdir()
    example = re.search(r'CODEOWNERS = """\\\n(.*?)"""', (HERE / "examples/b04_codeowners.py").read_text(), re.S)
    (folder / "CODEOWNERS").write_text(example.group(1))
    rows = "\n".join(f"| s{i} | w{i} | c{i} | v{i} |" for i in range(6))
    (folder / "playbook.md").write_text(
        "| Symptom | What happened | Safe command | How to verify |\n|---|---|---|---|\n" + rows + "\n")
    assert any("copies the lesson" in p for p in git_steps.check_build(folder))
    (folder / "CODEOWNERS").write_text("* @me\n/src/ @me\n/configs/ @me @mentor\n*.ipynb @me\n")
    assert git_steps.check_build(folder) == []
    (folder / "playbook.md").write_text("| Symptom | Fix |\n|---|---|\n| a | b |\n")
    assert len(git_steps.check_build(folder)) == 2


# ---- the lesson's structure ----------------------------------------------------------------------
def test_lesson_structure_and_labels():
    text = LESSON.read_text()
    for heading in ("## Sources", "### Primary sources", "### Secondary sources to expand with",
                    "### Unverified claims", "### 🧠 Think", "### 🔬 Do", "### 🛠 Build",
                    "### 🗣 Speak", "### 📓 Act", "## ✅ Check yourself"):
        assert heading in text, heading
    for n in range(1, 23):
        assert f'<a id="a{n}"></a>' in text
    for n in range(1, 18):
        assert f'<a id="b{n}"></a>' in text
    for sibling in ("00_aws_from_zero.md", "00_terraform_from_zero.md", "00_aws_terraform_git_enterprise.md"):
        assert sibling in text
    assert text.count("[from docs]") + text.count("**[from docs]**") >= 30
    lowered = text.lower()
    for forbidden in ("this assignment", "executor", "the integrator", "another job", "when available"):
        assert forbidden not in lowered
    assert not stale_owner_phrase(lowered)


def stale_owner_phrase(text: str) -> list[str]:
    """Places where the forbidden phrase "the owner" stands as two whole words (AGENTS.md,
    section 3: stale wording). A plain substring test also refused GitHub's own sentence
    "an approval from any of the owners is sufficient", where the words are "the owners"."""
    return [text[max(0, m.start() - 30):m.end() + 30] for m in re.finditer(r"\bthe\s+owner\b", text.lower())]


def test_stale_owner_phrase_matches_whole_words_only():
    for stale in ("ask the owner first", "The Owner decides.", "the owner's laptop", "(the owner)",
                  "the\nowner said", "the  owner", "as the owner."):
        assert stale_owner_phrase(stale), stale
    for fine in ("an approval from any of the owners is sufficient", "the code owner must approve",
                 "the ownership of a path", "CODEOWNERS", "the repository owner"):
        assert not stale_owner_phrase(fine), fine


def test_thread_audit_scores_100():
    out = subprocess.run([sys.executable, str(ROOT / "code/research/thread_audit.py"), str(LESSON)],
                         capture_output=True, text=True, check=True).stdout
    assert re.search(r"00_git_for_teams_and_enterprises\.md\s+five-block\s+100", out), out
