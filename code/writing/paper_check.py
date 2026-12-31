"""Conservative, standard-library paper audit; not a scientific validity judge."""
from __future__ import annotations
import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORDER = ('title', 'abstract', 'introduction', 'related work', 'method',
                 'experimental setup', 'results', 'discussion', 'limitations',
                 'conclusion', 'reproducibility statement')
WORKED = ROOT / 'code/writing/templates/paper_sections/worked_capstone_paper.md'
ALIASES = {'methods': 'method', 'methodology': 'method', 'experiments': 'experimental setup',
           'setup': 'experimental setup', 'reproducibility': 'reproducibility statement',
           'related works': 'related work', 'conclusions': 'conclusion'}
WORD = re.compile(r"[\w]+(?:[’'-][\w]+)*", re.UNICODE)
NUMBER = re.compile(r'(?<![\w])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w])')
UNIT = re.compile(r'^\s*(?:%|±|\\pm|nats?\b|bits?\b|seconds?\b|s\b|ms\b|hours?\b|'
                  r'tokens?\b|characters?\b|updates?\b|steps?\b|seeds?\b|runs?\b|'
                  r'parameters?\b|BLEU\b|points?\b|GB\b|MB\b|TFLOPS\b|FLOPs?\b|'
                  r'×|x\b|dimensionless\b|rate\b)', re.I)

def clean(text: str) -> str:
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    text = re.sub(r'```.*?```|~~~.*?~~~', '', text, flags=re.S)
    text = re.sub(r'(?<!\\)%[^\n]*', '', text) if '\\documentclass' in text else text
    return text

def prose(text: str) -> str:
    text = re.sub(r'`[^`]*`', '', text)
    text = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'https?://\S+', '', text)
    text = text.replace(r'\%', '%').replace('~', ' ').replace('$', '')
    text = re.sub(r'\\(?:label|cite\w*|ref|cref|Cref|eqref)\{[^}]*\}', '', text)
    return text

def canonical(name: str) -> str:
    name = re.sub(r'^\s*(?:\d+(?:\.\d+)*\.?\s+)', '', name).strip().lower()
    return ALIASES.get(name, name)

def parse_sections(text: str) -> list[tuple[str, str]]:
    """Top-level paper headings; Markdown ### subsections remain in their parent."""
    text = clean(text)
    if re.search(r'\\(?:section|title)\*?\{', text):
        text = re.sub(r'\\title\{([^{}]*)\}', r'\n@@title\n\1\n', text)
        text = re.sub(r'\\begin\{abstract\}', '\n@@abstract\n', text)
        text = re.sub(r'\\end\{abstract\}', '\n@@end abstract\n', text)
        text = re.sub(r'\\section\*?\{([^{}]*)\}', r'\n@@\1\n', text)
        pattern = re.compile(r'^@@(.+)$', re.M)
    else:
        pattern = re.compile(r'^#{1,2}\s+(.+?)\s*#*$', re.M)
    matches = list(pattern.finditer(text))
    sections = []
    for i, match in enumerate(matches):
        heading = match.group(1)
        name = canonical(heading)
        body = text[match.end():matches[i+1].start() if i+1 < len(matches) else len(text)]
        if match.group(0).startswith('# ') and i == 0 and name not in DEFAULT_ORDER:
            name, body = 'title', heading + '\n' + body
        if name != 'end abstract':
            sections.append((name, body.strip()))
    return sections

def audit(text: str, order=DEFAULT_ORDER, abstract_range=(130, 170)) -> dict:
    sections = parse_sections(text)
    names = [name for name, _ in sections]
    bodies = {name: body for name, body in sections}
    flags = []
    def flag(code, detail):
        flags.append({'code': code, 'detail': detail})
    for name in order:
        if name not in names or not WORD.search(prose(bodies.get(name, ''))):
            flag('missing-section', name)
    for name, count in Counter(names).items():
        if count > 1:
            flag('duplicate-section', name)
    positions = [names.index(name) for name in order if name in names]
    if positions != sorted(positions):
        flag('section-order', 'Expected: ' + ' → '.join(order))
    abstract_count = len(WORD.findall(prose(bodies.get('abstract', ''))))
    if not abstract_range[0] <= abstract_count <= abstract_range[1]:
        flag('abstract-length', f'{abstract_count} words; target {abstract_range[0]}–{abstract_range[1]}')
    intro = bodies.get('introduction', '')
    if not (re.search(r'contribution', intro, re.I) and
            re.search(r'^\s*(?:[-*+] |\d+[.)] |\\item\b)', intro, re.M)):
        flag('contributions', 'Introduction needs an explicit contributions list')
    limit_count = len(WORD.findall(prose(bodies.get('limitations', ''))))
    if limit_count < 80:
        flag('limitations-length', f'{limit_count} words; minimum 80')
    # Captions are declarations, not in-text references. Number each Markdown object.
    visible = clean(text)
    captions = re.findall(r'^\s*(?:\*\*)?(Figure|Table)\s+(\d+)\s*[:.]', visible, re.M | re.I)
    narrative = re.sub(r'^\s*(?:\*\*)?(?:Figure|Table)\s+\d+\s*[:.].*$', '', visible, flags=re.M | re.I)
    narrative = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', narrative)
    for kind, ident in captions:
        if not re.search(rf'\b{kind}\s+{ident}\b', narrative, re.I):
            flag('unreferenced-object', f'{kind.title()} {ident}')
    for match in re.finditer(r'\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}', visible, re.S):
        labels = re.findall(r'\\label\{([^}]+)\}', match.group(2))
        outside = visible[:match.start()] + visible[match.end():]
        if not labels or not any(re.search(r'\\(?:ref|cref|Cref|autoref)\{[^}]*\b' + re.escape(label) + r'\b[^}]*\}', outside) for label in labels):
            flag('unreferenced-object', labels[0] if labels else 'LaTeX object without label')
    for image in re.finditer(r'!\[[^\]]*\]\([^)]*\)', visible):
        following = visible[image.end():].lstrip().split('\n', 1)[0]
        if not re.match(r'(?:\*\*)?Figure\s+\d+\s*[:.]', following, re.I):
            flag('unnumbered-object', 'Markdown image needs an immediately following Figure N: caption')
    tables = re.findall(r'^\s*\|.*\n\s*\|\s*:?-{3,}', visible, re.M)
    if len(tables) > sum(k.lower() == 'table' for k, _ in captions):
        flag('unnumbered-object', 'Markdown table needs a Table N: caption')
    # A unit is local to the number, or inherited from its table column header.
    results = prose(bodies.get('results', ''))
    header = []
    for line_no, line in enumerate(results.splitlines(), 1):
        if re.match(r'^\s*(Figure|Table)\s+\d+[:.]', line, re.I):
            continue
        if '|' in line:
            cells = line.strip().strip('|').split('|')
            if not any(NUMBER.search(cell) for cell in cells) and not re.fullmatch(r'[\s|:\-]+', line):
                header = cells
            for col, cell in enumerate(cells):
                if NUMBER.search(cell) and col < len(header) and re.search(r'\((?:[^)]*(?:nats|bits|%|seconds|tokens|dimensionless|seed|rate)[^)]*)\)', header[col], re.I):
                    continue
                _check_numbers(cell, line_no, flag)
        else:
            _check_numbers(line, line_no, flag)
    # Expand capital-letter abbreviations on their FIRST occurrence; paths/code/refs excluded.
    body_text = '\n'.join(body for name, body in sections if name != 'references')
    body_text = prose(body_text)
    seen = set()
    for match in re.finditer(r'\b[A-Z][A-Z0-9]{1,7}s?\b', body_text):
        token = match.group()
        if token in seen:
            continue
        seen.add(token)
        before = body_text[max(0, match.start()-140):match.start()]
        after = body_text[match.end():match.end()+140]
        expanded_before = re.search(r'([A-Za-z][A-Za-z -]+)\s*\($', before)
        expanded_after = re.match(r'\s*\(([A-Za-z][A-Za-z -]+)\)', after)
        expansion = expanded_before or expanded_after
        if not expansion or len(expansion.group(1).split()) < 2:
            flag('undefined-acronym', token)
    return {'sections': names, 'abstract_words': abstract_count,
            'limitations_words': limit_count, 'flags': flags}

def _check_numbers(line, line_no, flag):
    line = re.sub(r'\b(?:Figure|Table|Equation|Section|seed)\s+\d+\b', '', line, flags=re.I)
    line = re.sub(r'\[[\d, .–-]+\]', '', line)  # numeric citations/intervals
    for match in NUMBER.finditer(line):
        before, after = line[:match.start()], line[match.end():]
        if UNIT.match(after) or re.search(r'(?:±|\\pm)\s*$', before):
            continue
        if re.match(r'\s*(?:to|–|-)\s*' + NUMBER.pattern, after):
            continue
        flag('bare-result-number', f'results line {line_no}: {match.group()} lacks local unit/interval')

def normalized(text):
    return WORD.findall(prose(clean(text)).lower())

def is_copy(text, worked):
    """Catch exact copies, renamed titles, reordered sections and modest paraphrase."""
    a, b = normalized(text), normalized(worked)
    if not a or not b:
        return False
    if SequenceMatcher(None, a, b, autojunk=False).ratio() >= .75:
        return True
    def shingles(words):
        return {tuple(words[i:i+8]) for i in range(max(0, len(words)-7))}
    sa, sb = shingles(a), shingles(b)
    return bool(sa and sb and len(sa & sb) / min(len(sa), len(sb)) >= .70)

def safe_output(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    protected = (root / 'runs').resolve()
    if resolved == protected or protected in resolved.parents or 'runs' in resolved.parts:
        raise ValueError('refuses output under runs/ (including symlinks)')
    return resolved

def render(result, source):
    lines = ['# Paper check', '', f'Draft: `{source}`', '',
             'Sections present: ' + ', '.join(result['sections']), '',
             f"Abstract: {result['abstract_words']} words; limitations: {result['limitations_words']} words.", '',
             f"Flags: {len(result['flags'])}", '']
    lines += [f"- **{f['code']}**: {f['detail']}" for f in result['flags']]
    lines += ['', 'Heuristic audit only: manually verify claims, citations, units, object references and acronym expansions.', '']
    return '\n'.join(lines)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('draft', nargs='?', type=Path)
    parser.add_argument('--out', type=Path, default=Path('work/writing/paper_check.md'))
    parser.add_argument('--order', default=','.join(DEFAULT_ORDER), help='comma-separated required section order')
    parser.add_argument('--abstract-min', type=int, default=130)
    parser.add_argument('--abstract-max', type=int, default=170)
    parser.add_argument('--check', action='store_true', help='gate the reader draft in current repository')
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        out = safe_output(args.out, root)
        draft = root / 'work/writing/paper_draft.md' if args.check else args.draft
        if args.check and args.draft is not None:
            parser.error('--check always checks work/writing/paper_draft.md; omit draft')
        if draft is None:
            parser.error('provide a draft or --check')
        if draft.resolve() == out:
            raise ValueError('report output must differ from draft input')
        if args.abstract_min < 1 or args.abstract_max < args.abstract_min:
            raise ValueError('invalid abstract limits')
        order = tuple(canonical(s) for s in args.order.split(',') if s.strip())
        if not order or len(order) != len(set(order)):
            raise ValueError('section order must be nonempty and unique')
        if args.check and (order != DEFAULT_ORDER or (args.abstract_min, args.abstract_max) != (130, 170)):
            raise ValueError('--check uses the fixed course rubric; custom settings are audit-only')
        text = draft.read_text()
        result = audit(text, order, (args.abstract_min, args.abstract_max))
        copied = args.check and is_copy(text, WORKED.read_text())
        if copied:
            result['flags'].append({'code': 'copied-worked-paper', 'detail': 'Write your own argument; cosmetic edits do not qualify'})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(result, draft))
        passed = len(result['flags']) <= 3 and not copied
        print(f"{'PASS' if passed else 'FAIL'}: {len(result['flags'])} flags; report {out.relative_to(root) if out.is_relative_to(root) else out}")
        return 0 if passed else 1
    except (OSError, ValueError) as exc:
        print(f'FAIL: {exc}')
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
