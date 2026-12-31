"""Link gate for the tutorial: local link targets and in-tutorial #anchors.

Reproduces runs/integration2/check_links.py (historical evidence, left unchanged): the
same files, the same masking of fenced and inline code, the same link syntax. It adds two
things:

1. Each missing target is classified. "Absent but gitignored" targets (paper PDFs,
   prereq/textbook/, course binaries) are refillable with a fetch/download script and do
   not fail the gate. Only a "truly missing" target, one git would track, fails it.
   ``--strict`` restores the old behaviour: any missing target fails.
2. ``#fragment`` links that point into a tutorial/ Markdown file (including same-file
   anchors) are checked against GitHub's heading slugs and explicit ``<a id=...>``
   anchors. Broken anchors are reported separately and do not fail the gate unless you
   pass ``--gate-anchors`` (one broken anchor existed when this checker was added; make
   anchors gating by default once the count is zero).
3. Every other Markdown file under prereq/ is checked too, in a section of its own whose
   lines begin with ``prereq:`` or ``PREREQ MISSING``, so the historical comparison above
   stays exact. A link into a folder of the prereq author copy that was not imported
   (prereq/README.md names them) is counted, not failed: the original lesson text is kept
   as written. Any other missing target that git would track fails the gate.

Run from anywhere:
    OMP_NUM_THREADS=4 .venv/bin/python code/research/check_links.py [--strict] [--gate-anchors] [--verbose]
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
EXTRA_FILES = ['README.md', 'MENTOR.md', 'prereq/README.md', 'notebooks/README.md', 'paper/README.md']
FENCE = re.compile(r'^(```|~~~)[^\n]*\n.*?^\1[^\n]*$', re.M | re.S)
INLINE_CODE = re.compile(r'`[^`\n]*`')
LINK = re.compile(r'\]\(\s*(<[^>]+>|[^)]+)\)|\bsrc="([^"]+)"')

# Where a reader gets each family of gitignored targets back.
REFILL = [
    ('paper/10_cited_in_chapters/', 'OMP_NUM_THREADS=4 .venv/bin/python paper/download_cited.py --only-missing'),
    ('paper/11_courses_and_books/', 'OMP_NUM_THREADS=4 .venv/bin/python paper/download_courses.py --only-missing'),
    ('paper/','OMP_NUM_THREADS=4 .venv/bin/python paper/download_papers.py'),
    ('prereq/textbook/', 'not in git: generated in the author copy; read the Markdown route in prereq/README.md'),
    ('courses/', 'bash courses/<slug>/fetch.sh'),
    ('runs/', 'recreated by the run that produced it (see that chapter)'),
]


# Folders of the prereq author copy that were not imported into this repository
# (prereq/README.md says so). Links into them are in the original lesson text.
PREREQ_NOT_IMPORTED = ('prereq/staging/', 'prereq/verification/', 'prereq/linux/verification/')


def checked_files(root: Path = ROOT) -> list[Path]:
    return sorted((root / 'tutorial').glob('*.md')) + [root / x for x in EXTRA_FILES]


def prereq_files(root: Path = ROOT) -> list[Path]:
    """Every Markdown file under prereq/ that the main list does not already hold."""
    main = {root / x for x in EXTRA_FILES}
    return sorted(p for p in (root / 'prereq').rglob('*.md')
                  if p not in main and not any(part.startswith('.') for part in p.relative_to(root).parts))


def mask_code(text: str) -> str:
    """Blank fenced blocks (keeping line count) and inline code (keeping offsets)."""
    text = FENCE.sub(lambda m: '\n' * m[0].count('\n'), text)
    return INLINE_CODE.sub(lambda m: ' ' * len(m[0]), text)


def links(path: Path):
    """Yield (line, target) for every local link in ``path``, exactly as the old checker."""
    s = mask_code(path.read_text())
    for m in LINK.finditer(s):
        raw = m[1] or m[2]
        target = raw[1:raw.index('>')] if raw.startswith('<') else raw.split()[0]
        try:
            u = urlsplit(target)
        except ValueError:
            continue
        if u.scheme or target.startswith('//'):
            continue
        yield s.count('\n', 0, m.start()) + 1, target, u


def gitignored(paths: list[Path], root: Path = ROOT) -> set[Path]:
    """The subset of ``paths`` git ignores, asked as a file and as a directory."""
    rel = []
    for p in paths:
        try:
            rel.append(os.path.relpath(os.path.normpath(p), root))
        except ValueError:
            continue
    rel = [r for r in rel if not r.startswith('..')]
    if not rel:
        return set()
    try:
        out = subprocess.run(['git', 'check-ignore', '--stdin'], cwd=root, text=True,
                             input=''.join(f'{r}\n{r}/\n' for r in rel), capture_output=True)
    except OSError:
        return set()
    if out.returncode not in (0, 1):
        return set()
    return {Path(os.path.normpath(root / line.rstrip('/'))) for line in out.stdout.splitlines()}


def refill_hint(path: Path, root: Path = ROOT) -> str:
    rel = os.path.relpath(path, root)
    for prefix, hint in REFILL:
        if rel.startswith(prefix):
            return hint
    return 'see the .gitignore comment for this path'


# ---- anchors -------------------------------------------------------------------------

def github_slug(heading: str) -> str:
    """GitHub's heading id: rendered text, lowercased, punctuation dropped, spaces to '-'."""
    codes = []

    def keep_code(m):
        codes.append(m[1])
        return f'\0{len(codes) - 1}\0'

    s = re.sub(r'`+([^`]*)`+', keep_code, heading.strip())
    s = re.sub(r'!\[([^\]]*)\]\([^)]*\)', '', s)                 # images render no text
    s = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', s)                # links render their text
    s = re.sub(r'<[^>]+>', '', s)                                 # inline HTML tags
    s = s.replace('*', '')
    s = re.sub(r'(?<!\w)_+(?=\S)|(?<=\S)_+(?!\w)', '', s)         # _emphasis_, not snake_case
    s = re.sub(r'\0(\d+)\0', lambda m: codes[int(m[1])], s)
    s = s.lower()
    s = re.sub(r'[^\w\- ]', '', s)
    return s.replace(' ', '-')


@lru_cache(maxsize=None)
def anchors(path: Path) -> frozenset[str]:
    """Every id a reader can link to in a Markdown file: headings (deduplicated) and <a id>."""
    text = FENCE.sub(lambda m: '\n' * m[0].count('\n'), path.read_text())
    found, seen = set(), {}
    for m in re.finditer(r'^ {0,3}#{1,6}[ \t]+(.+?)[ \t#]*$', text, re.M):
        slug = github_slug(m[1])
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        found.add(slug if n == 0 else f'{slug}-{n}')
    found.update(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', text))
    found.update(re.findall(r'\bid=["\']([^"\']+)["\']', text))
    return frozenset(found)


# ---- the check -----------------------------------------------------------------------

def check(root: Path = ROOT):
    files = checked_files(root)
    tutorial = (root / 'tutorial').resolve()
    count, missing, bad_anchors, anchor_count = 0, [], [], 0
    for p in files:
        for line, target, u in links(p):
            where = f'{os.path.relpath(p, root)}:{line}: {target}'
            if u.path:
                count += 1
                dest = p.parent / unquote(u.path)
                if not dest.exists():
                    missing.append((where, Path(os.path.normpath(dest))))
                    continue
            else:
                dest = p
            if u.fragment and dest.suffix == '.md' and dest.resolve().parent == tutorial \
                    and p.resolve().parent == tutorial:
                anchor_count += 1
                if unquote(u.fragment) not in anchors(dest.resolve()):
                    bad_anchors.append(where)
    ignored = gitignored([d for _, d in missing], root)
    absent = [(w, d) for w, d in missing if d in ignored]
    truly = [(w, d) for w, d in missing if d not in ignored]
    return dict(files=files, count=count, absent=absent, truly=truly,
                anchors=bad_anchors, anchor_count=anchor_count)


def check_prereq(root: Path = ROOT):
    """Local link targets of the Markdown files under prereq/, classified three ways."""
    files = prereq_files(root)
    count, missing = 0, []
    for p in files:
        for line, target, u in links(p):
            if not u.path:
                continue
            count += 1
            dest = p.parent / unquote(u.path)
            if not dest.exists():
                missing.append((f'{os.path.relpath(p, root)}:{line}: {target}', Path(os.path.normpath(dest))))
    ignored = gitignored([d for _, d in missing], root)
    absent = [(w, d) for w, d in missing if d in ignored]
    rest = [(w, d) for w, d in missing if d not in ignored]
    outside = lambda d: (os.path.relpath(d, root) + '/').startswith(PREREQ_NOT_IMPORTED)
    return dict(files=files, count=count, absent=absent,
                not_imported=[(w, d) for w, d in rest if outside(d)],
                truly=[(w, d) for w, d in rest if not outside(d)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--strict', action='store_true',
                    help='old behaviour: any missing target fails, gitignored or not')
    ap.add_argument('--verbose', action='store_true', help='list every gitignored absent target')
    ap.add_argument('--gate-anchors', action='store_true', help='broken in-tutorial anchors fail the gate')
    ap.add_argument('--root', type=Path, default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    r = check(a.root.resolve())
    print(f"Checked {r['count']} local paths in {len(r['files'])} files (fragments checked separately).")
    hints = {}
    for where, dest in r['absent']:
        hints.setdefault(refill_hint(dest, a.root.resolve()), []).append(where)
        if a.verbose or a.strict:
            print('ABSENT (gitignored) ' + where)
    for where, _ in r['truly']:
        print('MISSING ' + where)
    for where in r['anchors']:
        print('BROKEN ANCHOR ' + where)
    print(f"{len(r['absent'])} absent but gitignored (refillable).")
    for hint, items in hints.items():
        print(f'  {len(items)} refill with: {hint}')
    print(f"{len(r['truly'])} truly missing targets.")
    gate = ' (gating)' if a.gate_anchors else ' (report only; --gate-anchors to fail on them)'
    print(f"{len(r['anchors'])} broken anchors (of {r['anchor_count']} in-tutorial #fragment links){gate}.")
    failed = bool(r['truly']) or (a.gate_anchors and bool(r['anchors']))
    q = check_prereq(a.root.resolve())
    if q['files']:
        print(f"prereq: checked {q['count']} local paths in {len(q['files'])} more files under prereq/.")
        if a.verbose:
            for where, _ in q['not_imported']:
                print('PREREQ NOT IMPORTED ' + where)
        for where, _ in q['truly']:
            print('PREREQ MISSING ' + where)
        print(f"prereq: {len(q['not_imported'])} into author-copy folders that were not imported "
              f"(see prereq/README.md); {len(q['absent'])} absent but gitignored; "
              f"{len(q['truly'])} truly missing targets.")
        failed = failed or bool(q['truly'])
    if a.strict:
        print(f"--strict: {len(r['absent']) + len(r['truly'])} missing targets.")
        failed = failed or bool(r['absent'])
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
