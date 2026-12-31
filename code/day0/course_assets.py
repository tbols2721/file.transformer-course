"""Tell a gitignored, refillable course asset apart from a truly missing file.

A fresh clone lacks every gitignored file: the PDFs, images, recordings and history
bundles that each course's ``fetch.sh`` restores. The course-shelf tests use these
helpers so that such an absence becomes a skip that names the refill command, while a
broken link to a file git should track still fails.

A missing path counts as "absent but refillable" when git ignores it (as a file or as a
directory), or when it is a directory that holds a refillable manifest entry (git does
not track empty directories, so a folder of ignored PDFs vanishes as a whole).
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _norm(path) -> Path:
    """Absolute path with ``.`` and ``..`` removed lexically (symlinks untouched)."""
    return Path(os.path.normpath(Path(path).absolute()))


def ignored(paths) -> set[Path]:
    """Return the subset of ``paths`` (normalised, absolute) that git ignores here.

    Tracked files are never reported, so a deleted tracked file stays "missing". Outside a
    git checkout (no ``git`` or no ``.git``) nothing is reported and every absence fails.
    """
    rel = []
    for p in map(_norm, paths):
        try:
            rel.append(str(p.relative_to(ROOT)))
        except ValueError:
            continue
    if not rel:
        return set()
    try:
        result = subprocess.run(['git', 'check-ignore', '--stdin'], cwd=ROOT, text=True,
                                input=''.join(f'{r}\n{r}/\n' for r in rel), capture_output=True)
    except OSError:
        return set()
    if result.returncode not in (0, 1):
        return set()
    # Each path is asked twice, as a file and as a directory ("assets/" rules match only
    # the second form); the trailing slash is dropped from the answer.
    return {_norm(ROOT / line.rstrip('/')) for line in result.stdout.splitlines()}


def split_absent(paths, refillable=()) -> tuple[list[Path], list[Path]]:
    """Split missing ``paths`` into (truly missing, absent but refillable), normalised.

    ``refillable`` holds paths a fetch script restores (from a downloads manifest).
    Paths that exist are dropped.
    """
    absent = [_norm(p) for p in paths if not Path(p).exists()]
    known = ignored(absent)
    refill = [_norm(p) for p in refillable]
    truly, restorable = [], []
    for p in absent:
        if p in known or any(r == p or r.is_relative_to(p) for r in refill):
            restorable.append(p)
        else:
            truly.append(p)
    return truly, restorable


def refill_hint(folder) -> str:
    """The restore command for one course folder, as a reader would type it."""
    rel = _norm(folder).relative_to(ROOT)
    return (f'bash {rel}/fetch.sh (images and other binaries over 100 KB: re-clone the '
            f'source commit that {rel}/README.md names)')


def check_targets(pairs, refill: str, refillable=()) -> None:
    """Fail on links whose target is truly missing; skip when only refillable ones are absent.

    ``pairs`` is an iterable of ``(label, absolute_target_path)``; ``refill`` is the
    command a reader runs to restore the ignored files.
    """
    pairs = list(pairs)
    truly, restorable = split_absent([p for _, p in pairs], refillable)
    truly, restorable = set(truly), set(restorable)
    broken = [label for label, p in pairs if _norm(p) in truly]
    assert not broken, 'Missing link targets (not gitignored, so git should have them):\n' + '\n'.join(broken[:80])
    absent = [label for label, p in pairs if _norm(p) in restorable]
    if absent:
        pytest.skip(f'{len(absent)} target(s) are gitignored and absent on this checkout '
                    f'(first: {absent[0]}); restore them with: {refill}')


def require(paths, refill: str, refillable=()) -> None:
    """Skip when required asset files are gitignored and absent; fail when truly missing."""
    check_targets([(str(p), p) for p in paths], refill, refillable)


def skip_if_output_names_absent(output: str, paths, refill: str) -> None:
    """Skip a failed replay whose output names an ignored, absent asset as the cause."""
    for p in paths:
        p = Path(p)
        if not p.exists() and str(p) in output and _norm(p) in ignored([p]):
            pytest.skip(f'needs gitignored {p.relative_to(ROOT)}, absent on this checkout; '
                        f'restore it with: {refill}')
