#!/usr/bin/env python3
"""Start reader work without replacing existing notes. Run from any directory."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]

SCORE_SHEET = """# Entry diagnostic — {date}

Closed book. Fill the prediction line before Part A. 1 point per item only when the whole answer is right.

Prediction (before starting): A __/10  B __/10  C __/10  D __/10  total __/40

| Part | Score | Time used | Items missed (numbers) |
|---|---:|---:|---|
| A  math by hand | /10 | | |
| B  code (checker: score.json in this folder) | /10 | | |
| C  Linux and the GPU | /10 | | |
| D  reading research | /10 | | |
| **Total** | **/40** | | |

Prediction score (hit / near / miss per part):
Gaps (what the misses have in common):
Path and first chapter (from the scoring table in tutorial/00b_diagnostic.md):
Next sitting (date, three months out):
"""


def destination(kind: str, name: str | None, today: str) -> Path:
    if re.fullmatch(r'ch\d{2}[bc]?', kind) and name is None:
        return Path('chapters') / kind
    if re.fullmatch(r'day0/[a-z0-9][a-z0-9_-]*', kind) and name is None:
        return Path(kind)
    if re.fullmatch(r'phd/[1-5]', kind) and name is None:
        return Path('phd') / ('part' + kind[-1])
    if kind == 'phd/primer' and name is None:
        return Path('phd/primer')
    if kind in ('phd', 'diagnostic') and name is None:
        return Path(kind) / today if kind == 'diagnostic' else Path(kind)
    if kind in ('paper', 'project') and name and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        return Path('papers' if kind == 'paper' else 'projects') / name
    raise ValueError('use ch07, day0/git, phd, diagnostic, paper <id>, or project <slug>')


def start(kind: str, name: str | None = None, *, root: Path = ROOT, today: str | None = None) -> Path:
    today = today or date.today().isoformat()
    relative = destination(kind, name, today)
    work = root / 'work'
    target = work / relative
    # Resolve before writing: a symlink must not route a scaffold outside work/.
    if work.is_symlink() or not target.resolve().is_relative_to(work.resolve()):
        raise ValueError('destination must stay inside work/')
    journal = work / 'journal.md'
    if journal.is_symlink():
        raise ValueError('journal must not be a symlink')
    if kind == 'diagnostic':
        # A test, not a lesson: one score sheet per sitting; the Part B checker writes score.json beside it.
        sheet = target / 'scores.md'
        if sheet.exists() or sheet.is_symlink():
            raise FileExistsError(f'refusing to overwrite {sheet}')
        target.mkdir(parents=True, exist_ok=True)
        sheet.write_text(SCORE_SHEET.format(date=today))
        if not journal.exists():
            journal.write_text('# Work journal\n\nDate · What you worked on · Entry\n\n')
        with journal.open('a') as stream:
            stream.write(f'{today} · diagnostic · [scores]({(relative / "scores.md").as_posix()})\n')
        print(f'Created {sheet.relative_to(root)}')
        print(f'Part B stubs: .venv/bin/python code/research/diagnostic_check.py --init {target.relative_to(root)}')
        return target
    files = ['log.md', 'notes.md', 'critique.md', 'code/README.md',
             'notebooks/README.md', 'figures/README.md', 'speak/README.md', 'speak/abstract.md']
    for rel in files:
        p = target / rel
        if p.exists() or p.is_symlink():
            raise FileExistsError(f'refusing to overwrite {p}')
        if not p.resolve().is_relative_to(work.resolve()):
            raise ValueError('destination must stay inside work/')
    template_dir = root / 'code/research'
    log = (template_dir / 'research_log_template.md').read_text()
    log = log.replace('Date (include timezone):', f'Date (include timezone): {today} — timezone:')
    notes = (template_dir / 'notes_template.md').read_text().format(chapter=kind + (' ' + name if name else ''), date=today)
    target.mkdir(parents=True, exist_ok=True)
    (target / 'log.md').write_text(log)
    (target / 'notes.md').write_text(notes)
    (target / 'critique.md').write_text('# Critique\n\nModel and date:\n\n## Critique received (verbatim)\n\n## Three-line response\n\nAgree:\nDisagree with evidence:\nNext step:\n')
    descriptions = {'code': 'Keep your scripts and modified copies here; leave program code unchanged.',
                    'notebooks': 'Keep notebook outputs; clear large outputs before committing.',
                    'figures': 'Keep the plots you make here.',
                    'speak': 'Write abstract.md (150 words) and keep your two-minute recording here; audio is gitignored.'}
    for folder, description in descriptions.items():
        (target / folder).mkdir(exist_ok=True)
        (target / folder / 'README.md').write_text(description + '\n')
    (target / 'speak/abstract.md').write_text('# Abstract\n\nWrite 150 words: claim, why, evidence, caveat.\n')
    entry = relative / 'log.md'
    if not journal.exists():
        journal.write_text('# Work journal\n\nDate · What you worked on · Entry\n\n')
    with journal.open('a') as stream:
        stream.write(f'{today} · {kind}' + (f' {name}' if name else '') + f' · [entry]({entry.as_posix()})\n')
    print(f'Created {target.relative_to(root)}')
    if kind.startswith('ch'):
        index = work / 'chapters/README.md'
        if index.exists():
            match = re.search(r'^- ' + re.escape(kind) + r':.*$', index.read_text(), re.M | re.I)
            if match:
                print(match.group(0))
    if name is None:
        print(f'Begin: OMP_NUM_THREADS=4 .venv/bin/python code/research/lesson.py {kind if kind != "phd" else "phd/primer"}')
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind')
    parser.add_argument('name', nargs='?')
    args = parser.parse_args(argv)
    try:
        start(args.kind, args.name)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
