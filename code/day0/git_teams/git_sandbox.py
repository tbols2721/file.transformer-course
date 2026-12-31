#!/usr/bin/env python3
"""Throwaway Git repositories driven from Python, isolated from your real Git setup.

Importing this module has no side effects. Nothing happens until you call
``Sandbox.create()``, which makes a new temporary directory. Every Git command
that the sandbox runs uses:

* ``HOME`` and ``XDG_CONFIG_HOME`` inside the sandbox, so ``~/.gitconfig`` is never read;
* ``GIT_CONFIG_GLOBAL`` pointed at an empty file inside the sandbox, so
  ``git config --global`` writes there and never to your real global file;
* ``GIT_CONFIG_NOSYSTEM=1``, so ``/etc/gitconfig`` is ignored;
* a fixed author, committer and clock, so every object ID is reproducible.

The pure-Python readers (``blob_id``, ``read_object``, ``parse_tree``,
``read_ref``) open files under ``.git`` directly, to show what Git stores.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path

# 2026-12-08 12:00:00 UTC as seconds since 1970-01-01 (the Unix epoch).
BASE_TIME = 1796731200
AUTHOR = ("Ada Example", "ada@example.invalid")

# Commands that can create a commit or tag object. Only these advance the
# sandbox clock, so adding read-only commands such as `status` never changes IDs.
WRITING_COMMANDS = {"commit", "merge", "rebase", "cherry-pick", "revert", "tag",
                    "stash", "pull", "am", "subtree", "submodule", "bisect"}

# Environment variables from the parent shell that could redirect Git.
_REDIRECTING = ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_CEILING_DIRECTORIES",
                "GIT_SSH", "GIT_SSH_COMMAND", "GIT_ASKPASS", "SSH_ASKPASS", "GIT_TRACE",
                "GIT_CONFIG", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS")


class Sandbox:
    """A temporary directory holding one or more practice repositories."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.home = self.root / "home"
        self.global_config = self.root / "global.gitconfig"
        self.clock = 0  # minutes since BASE_TIME

    @classmethod
    def create(cls, prefix: str = "git-teams-") -> "Sandbox":
        root = Path(tempfile.mkdtemp(prefix=prefix))
        box = cls(root)
        box.home.mkdir()
        box.global_config.write_text("")  # an empty "global" config that we own
        return box

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _REDIRECTING}
        when = f"{BASE_TIME + 60 * self.clock} +0000"
        env.update({
            "HOME": str(self.home),
            "XDG_CONFIG_HOME": str(self.home / ".config"),
            "GIT_CONFIG_GLOBAL": str(self.global_config),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": AUTHOR[0], "GIT_AUTHOR_EMAIL": AUTHOR[1],
            "GIT_COMMITTER_NAME": AUTHOR[0], "GIT_COMMITTER_EMAIL": AUTHOR[1],
            "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when,
            "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true", "GIT_PAGER": "cat",
            "PAGER": "cat", "LC_ALL": "C", "LANG": "C", "TZ": "UTC",
        })
        return env

    def clean(self, text: str) -> str:
        """Replace the random temporary path with a stable placeholder."""
        real = str(self.root.resolve())
        return text.replace(real, "$SANDBOX").replace(str(self.root), "$SANDBOX")

    def run(self, args: list[str], cwd: Path | None = None, check: bool = True,
            stdin: str | None = None) -> subprocess.CompletedProcess:
        if args and args[0] == "git" and _subcommand(args) in WRITING_COMMANDS:
            self.clock += 1
        proc = subprocess.run(args, cwd=cwd or self.root, env=self.env(), input=stdin,
                              capture_output=True, text=True)
        if check and proc.returncode != 0:
            raise RuntimeError(f"{' '.join(args)} failed ({proc.returncode}):\n"
                               + self.clean(proc.stdout + proc.stderr))
        return proc

    def init(self, name: str, *options: str) -> "Repo":
        self.run(["git", "init", "-q", "-b", "main", *options, name])
        return Repo(self, self.root / name)

    def bare(self, name: str) -> "Repo":
        self.run(["git", "init", "-q", "--bare", "-b", "main", name])
        return Repo(self, self.root / name)

    def clone(self, source: "Repo", name: str, *options: str) -> "Repo":
        self.run(["git", "clone", "-q", *options, str(source.path), name])
        return Repo(self, self.root / name)

    def remove(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "Sandbox":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


class Repo:
    """One repository inside a sandbox."""

    def __init__(self, box: Sandbox, path: Path):
        self.box = box
        self.path = Path(path)
        bare = not (self.path / ".git").exists() and (self.path / "HEAD").exists()
        self.git_dir = self.path if bare else self.path / ".git"

    # ---- running Git -------------------------------------------------------
    def git(self, *args: str, check: bool = True, stdin: str | None = None) -> str:
        """Run git in this repository and return stdout+stderr as text."""
        proc = self.box.run(["git", *args], cwd=self.path, check=check, stdin=stdin)
        return self.box.clean(proc.stdout + proc.stderr).rstrip("\n")

    def show(self, *args: str, check: bool = True) -> int:
        """Print `$ git ...` and its output, like a terminal transcript."""
        proc = self.box.run(["git", *args], cwd=self.path, check=check)
        print("$ git " + " ".join(_quote(a) for a in args))
        out = self.box.clean(proc.stdout + proc.stderr).rstrip("\n")
        if out:
            print(out)
        if proc.returncode:
            print(f"(exit status {proc.returncode})")
        return proc.returncode

    # ---- files ---------------------------------------------------------------
    def write(self, relpath: str, text: str) -> None:
        target = self.path / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def read(self, relpath: str) -> str:
        return (self.path / relpath).read_text()

    def commit_file(self, relpath: str, text: str, message: str) -> str:
        """Write, stage and commit one file; return the short commit ID."""
        self.write(relpath, text)
        self.git("add", relpath)
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "--short", "HEAD")

    # ---- views ---------------------------------------------------------------
    def graph(self, *refs: str) -> None:
        """Print the commit graph: one line per commit, newest first."""
        args = ["log", "--graph", "--format=%h %s%d"] + (list(refs) or ["--all"])
        print(self.git(*args))

    def areas(self, *paths: str) -> None:
        """Print what each path contains in the working tree, the index and HEAD."""
        rows = [("path", "working tree", "index (staged)", "HEAD commit")]
        for p in paths:
            work = self.path / p
            w = _short(work.read_text()) if work.exists() else "-"
            i = self.box.run(["git", "show", f":{p}"], cwd=self.path, check=False)
            i = _short(i.stdout) if i.returncode == 0 else "-"
            h = self.box.run(["git", "show", f"HEAD:{p}"], cwd=self.path, check=False)
            h = _short(h.stdout) if h.returncode == 0 else "-"
            rows.append((p, w, i, h))
        widths = [max(len(r[c]) for r in rows) for c in range(4)]
        for n, r in enumerate(rows):
            print("| " + " | ".join(r[c].ljust(widths[c]) for c in range(4)) + " |")
            if n == 0:
                print("|" + "|".join("-" * (w + 2) for w in widths) + "|")


# ---- reading .git with plain Python --------------------------------------------
def blob_id(data: bytes, algorithm: str = "sha1") -> str:
    """Object ID of a blob: hash of b"blob <size>\\0" followed by the content."""
    header = b"blob " + str(len(data)).encode() + b"\0"
    return hashlib.new(algorithm, header + data).hexdigest()


def loose_path(repo: Repo, oid: str) -> Path:
    return repo.git_dir / "objects" / oid[:2] / oid[2:]


def read_object(repo: Repo, oid: str) -> tuple[str, int, bytes]:
    """Inflate a loose object file and split it into (type, size, body)."""
    raw = zlib.decompress(loose_path(repo, oid).read_bytes())
    header, body = raw.split(b"\0", 1)
    kind, size = header.decode().split(" ")
    assert int(size) == len(body)
    return kind, int(size), body


def parse_tree(body: bytes, id_bytes: int = 20) -> list[tuple[str, str, str]]:
    """Split a tree body into (mode, name, object ID) entries."""
    entries, i = [], 0
    while i < len(body):
        space = body.index(b" ", i)
        nul = body.index(b"\0", space)
        mode = body[i:space].decode()
        name = body[space + 1:nul].decode()
        oid = body[nul + 1:nul + 1 + id_bytes].hex()
        entries.append((mode, name, oid))
        i = nul + 1 + id_bytes
    return entries


def read_ref(repo: Repo, name: str) -> str:
    """Read a ref file such as HEAD or refs/heads/main (falls back to packed-refs)."""
    path = repo.git_dir / name
    if path.exists():
        return path.read_text().strip()
    packed = repo.git_dir / "packed-refs"
    if packed.exists():
        for line in packed.read_text().splitlines():
            if line.endswith(" " + name):
                return line.split(" ")[0]
    raise KeyError(name)


def _subcommand(args: list[str]) -> str:
    """The Git subcommand in ["git", "-c", "k=v", "commit", ...] is "commit"."""
    i = 1
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-c", "-C") else 1
    return args[i] if i < len(args) else ""


def _short(text: str, width: int = 22) -> str:
    one = text.replace("\n", "\\n")
    return one if len(one) <= width else one[: width - 3] + "..."


def _quote(arg: str) -> str:
    return f"'{arg}'" if (not arg or any(c in arg for c in " \t\"$&|;<>*?()")) else arg
