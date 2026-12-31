"""Local submission preflight, not a venue compliance certificate or scientific review."""
from __future__ import annotations
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from figure_check import audit_saved, safe_out


def bib_entries(text):
    """Read balanced braced/quoted BibTeX entries; retain fields, handle nested titles.

    String concatenation is left literal. Crossref inheritance is not resolved.
    Malformed entries fail rather than silently disappearing.
    """
    entries = []
    pos = 0
    while match := re.search(r'@(\w+)\s*([{(])', text[pos:]):
        kind = match[1].lower()
        start = pos + match.end()
        close = '}' if match[2] == '{' else ')'
        depth, quoted, escaped, end = 0, False, False, start
        for end in range(start, len(text)):
            c = text[end]
            if escaped:
                escaped = False
                continue
            if c == '\\':
                escaped = True
                continue
            if c == '"' and depth == 0:
                quoted = not quoted
            if quoted:
                continue
            if c == close and depth == 0:
                break
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
        else:
            raise ValueError('unterminated BibTeX entry')
        body = text[start:end]
        pos = end + 1
        if kind in {'comment', 'preamble', 'string'}:
            continue
        if ',' not in body:
            raise ValueError('BibTeX entry missing key/field separator')
        key, rest = body.split(',', 1)
        fields = {}
        # split commas only at top level, respecting braces and quotes
        parts, buf, depth, quoted, escaped = [], [], 0, False, False
        for c in rest + ',':
            if escaped:
                buf.append(c)
                escaped = False
                continue
            if c == '\\':
                buf.append(c)
                escaped = True
                continue
            if c == '"' and depth == 0:
                quoted = not quoted
            if not quoted:
                if c == '{': depth += 1
                if c == '}': depth -= 1
            if c == ',' and depth == 0 and not quoted:
                parts.append(''.join(buf).strip())
                buf = []
            else:
                buf.append(c)
        for part in parts:
            if not part:
                continue
            if '=' not in part:
                raise ValueError(f'malformed field in {key}')
            name, value = part.split('=', 1)
            fields[name.strip().lower()] = value.strip().strip('{}"').strip()
        entries.append((kind, key.strip(), fields))
    return entries


def check_bib(path):
    issues = []
    try:
        entries = bib_entries(path.read_text())
        if not entries:
            return [f'{path.name}: no bibliography entries']
        seen = set()
        for kind, key, fields in entries:
            if key in seen:
                issues.append(f'{path.name}: duplicate key {key}')
            seen.add(key)
            required = ['title', 'year']
            if not fields.get('author') and not fields.get('editor'):
                issues.append(f'{key}: missing author or editor')
            if kind == 'article': required += ['journal']
            if kind == 'inproceedings': required += ['booktitle']
            if kind == 'book': required += ['publisher']
            for field in required:
                if not fields.get(field):
                    issues.append(f'{key}: missing {field}')
            if 'year' in fields and not re.fullmatch(r'\d{4}', fields['year']):
                issues.append(f'{key}: year is not four digits')
            if 'crossref' in fields:
                issues.append(f'{key}: crossref inheritance needs manual resolution')
    except (OSError, ValueError) as exc:
        issues.append(f'{path}: {exc}')
    return issues


def figure_paths(text, draft):
    paths = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', text)
    paths += re.findall(r'!\[[^\]]*\]\(([^\s)]+)(?:\s+"[^"]*")?\)', text)
    result = []
    for name in paths:
        path = draft.parent / name.strip('<>')
        if not path.suffix:
            path = next((path.with_suffix(ext) for ext in ('.pdf', '.png', '.jpg', '.svg')
                         if path.with_suffix(ext).is_file()), path)
        if path.resolve() not in {item.resolve() for item in result}:
            result.append(path)
    return result


def check(draft, *, anonymous=True, identities=(), pdf=None, max_pages=None, gate=False,
          directory=Path('work/writing/submission')):
    issues, notes = [], []
    if draft is None:
        candidates = sorted(directory.glob('*.md')) + sorted(directory.glob('*.tex'))
        if len(candidates) != 1:
            return ['done-when needs exactly one .md or .tex draft in ' + str(directory)], notes
        draft = candidates[0]
    draft = Path(draft)
    if gate and draft.resolve().parent != directory.resolve():
        issues.append('done-when draft must be directly inside ' + str(directory))
    if not draft.is_file():
        return issues + ['missing draft: ' + str(draft)], notes
    if draft.suffix not in {'.md', '.tex'}:
        issues.append('draft must be .md or .tex')
    text = draft.read_text()
    if len(text.split()) < 80:
        issues.append('draft under 80 whitespace words: substantive text required for this gate')
    if re.search(r'\{\{|\b(?:TODO|TBD|PLACEHOLDER)\b', text):
        issues.append('unresolved placeholder in draft')
    if not re.search(r'(?:^#+\s+.*checklist|\\(?:sub)*section\*?\{[^}]*checklist)', text, re.I|re.M):
        issues.append('missing checklist section')
    ack = re.search(r'(?:^#+\s+.*acknowledg|\\(?:sub)*section\*?\{[^}]*acknowledg)', text, re.I|re.M)
    if anonymous:
        if ack:
            issues.append('acknowledgements present in anonymous draft')
        patterns = [r'our\s+previous\s+work', r'https?://(?:www\.)?github\.com/[\w.-]+',
                    r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',
                    r'\\(?:affiliation|institute)\s*\{[^}]+\}',
                    r'\b(?:University|Institute of|Laboratory of)\b',
                    r'^Author(?:s)?\s*:\s*(?!Anonymous)[^\n]+']
        for pattern in patterns:
            if re.search(pattern, text, re.I|re.M):
                issues.append('possible identity leak: ' + pattern)
        for author in re.findall(r'\\author\s*\{([^}]+)\}', text):
            if author.strip().lower() not in {'anonymous', 'anonymous authors'}:
                issues.append('nonanonymous author field')
        for identity in identities:
            if identity.casefold() in text.casefold():
                issues.append('configured identity found: ' + identity)
    else:
        notes.append('nonanonymous mode: acknowledgements permitted, not required')
    figures = figure_paths(text, draft)
    if gate and len(figures) < 2:
        issues.append('done-when needs at least 2 distinct referenced figure files')
    for figure in figures:
        if gate and not figure.resolve().is_relative_to(directory.resolve()):
            issues.append(f'{figure.name}: done-when figures must be inside submission directory')
        result = audit_saved(figure)
        issues.extend(f'{figure.name}: {item}' for item in result['issues'])
        notes.append(f'figure {figure.name}: {result}')
    bibs = sorted(draft.parent.glob('*.bib'))
    if not bibs:
        issues.append('no .bib file beside draft')
    for bib in bibs:
        issues.extend(check_bib(bib))
    if pdf is not None:
        if not Path(pdf).is_file():
            issues.append('missing PDF')
        elif not shutil.which('pdfinfo'):
            issues.append('pdfinfo unavailable: page count unverified')
        else:
            proc = subprocess.run(['pdfinfo', str(Path(pdf).resolve())], capture_output=True, text=True)
            match = re.search(r'^Pages:\s+(\d+)', proc.stdout, re.M)
            if proc.returncode or not match:
                issues.append('pdfinfo could not read PDF')
            else:
                pages = int(match[1])
                notes.append(f'PDF total pages: {pages}; content-page boundary requires manual inspection')
                if max_pages is not None and pages > max_pages:
                    issues.append(f'PDF total pages {pages} exceeds configured total cap {max_pages}')
                if anonymous:
                    metadata = re.search(r'^Author:\s*(.*)', proc.stdout, re.M)
                    if metadata and metadata[1].strip().lower() not in {'', 'anonymous', 'anonymous authors'}:
                        issues.append('PDF Author metadata may identify authors')
        if anonymous and shutil.which('pdftotext') and Path(pdf).is_file():
            proc = subprocess.run(['pdftotext', str(Path(pdf).resolve()), '-'], capture_output=True, text=True)
            if proc.returncode:
                issues.append('PDF text extraction failed')
            for identity in identities:
                if identity.casefold() in proc.stdout.casefold():
                    issues.append('configured identity in PDF text: ' + identity)
    else:
        notes.append('No PDF supplied: compilation, page count and PDF identity audit not performed')
    notes.append('Heuristics only: manually inspect references, anonymous supplements, figure meaning and venue rules.')
    return issues, notes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('draft', nargs='?', type=Path)
    p.add_argument('--pdf', type=Path)
    p.add_argument('--max-pages', type=int, help='total PDF cap, not automatic main-text page count')
    p.add_argument('--identity', action='append', default=[], help='repeat for own names, affiliations and handles')
    p.add_argument('--non-anonymous', action='store_true')
    p.add_argument('--check', action='store_true', help='gate on reader submission directory')
    p.add_argument('--directory', type=Path, default=Path('work/writing/submission'))
    p.add_argument('--out', type=Path, default=Path('work/writing/submission_check.md'))
    args = p.parse_args(argv)
    try:
        out = safe_out(args.out)
        if not args.check and args.draft is None:
            p.error('supply draft or --check')
        issues, notes = check(args.draft, anonymous=not args.non_anonymous,
                              identities=args.identity, pdf=args.pdf, max_pages=args.max_pages,
                              gate=args.check, directory=args.directory)
        report = '# Submission preflight\n\n' + ('FAIL' if issues else 'PASS') + '\n\n'
        report += '\n'.join('- ' + item for item in issues) + '\n\n## Audit notes\n\n'
        report += '\n'.join('- ' + item for item in notes) + '\n'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report)
        print(('FAIL' if issues else 'PASS') + f': {len(issues)} issue(s); report {out}')
        for issue in issues:
            print('- ' + issue)
        return int(bool(issues))
    except (OSError, ValueError) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
