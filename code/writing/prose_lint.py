#!/usr/bin/env python3
"""Conservative, dependency-free prose review prompts, not a grammar parser."""
import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
WORD = re.compile(r"\b[\w]+(?:['’−-][\w]+)*\b")
PASSIVE = re.compile(r'\b(?:am|is|are|was|were|be|been|being)\s+(?:(?:\w+ly|not)\s+){0,2}(?:\w+ed|built|given|shown|seen|known|found|made|written|chosen|taken|held|sent|set|run)\b', re.I)

@dataclass(frozen=True)
class Flag:
    line: int
    rule: str
    kind: str
    message: str


def prose_lines(text, suffix='.md'):
    """Preserve physical line numbers; omit code, URLs and markup, not quotations.

    This is intentionally a small extractor, not a Markdown/TeX implementation.
    Fenced examples are excluded; block quotations and table cells are included.
    """
    fence = None
    tex_skip = False
    result = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw
        if suffix in {'.md', '.markdown'}:
            marker = re.match(r'^\s*(`{3,}|~{3,})', line)
            if marker:
                token = marker[1]
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence):
                    fence = None
                result.append((number, ''))
                continue
            if fence:
                result.append((number, ''))
                continue
            line = re.sub(r'`+[^`]*`+', '§', line)
            line = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', line)
            line = re.sub(r'^\s{0,3}(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+\.\s+)', '', line)
            line = line.replace('**', '').replace('*', '')
        elif suffix == '.tex':
            if re.search(r'\\begin\{(?:verbatim|lstlisting|minted|tabular|thebibliography)\}', line):
                tex_skip = True
            if tex_skip:
                if re.search(r'\\end\{(?:verbatim|lstlisting|minted|tabular|thebibliography)\}', line):
                    tex_skip = False
                result.append((number, ''))
                continue
            line = re.sub(r'(?<!\\)%.*', '', line)
            line = line.replace(r'\%', '%')
            line = re.sub(r'\\(?:url|path|texttt|cite|ref|label)\{[^}]*\}', '', line)
            line = re.sub(r'\\(?:begin|end|documentclass|usepackage)\{[^}]*\}', '', line)
            line = re.sub(r'\\[A-Za-z]+(?:\[[^]]*\])?', '', line)
            line = line.replace('{', '').replace('}', '')
        line = re.sub(r'https?://\S+', '', line)
        result.append((number, line.strip()))
        if suffix in {'.md', '.markdown'} and raw.lstrip().startswith('|'):
            result.append((number, ''))
    return result


def sentences(lines):
    """Join soft wraps; protect decimals, common abbreviations, and rule IDs."""
    chunks, current = [], []
    for n, text in lines + [(0, '')]:
        if text:
            current.append((n, text))
        elif current:
            chunks.append(current)
            current = []
    for chunk in chunks:
        joined, positions = '', []
        for n, text in chunk:
            joined += text + ' '
            positions.extend([n] * (len(text) + 1))
        protected = re.sub(r'\b(?:e\.g\.|i\.e\.|et al\.|cf\.|vs\.|Fig\.|Eq\.|Dr\.)', lambda m: m[0].replace('.', '\u2024'), joined)
        protected = re.sub(r'(?<=\d)\.(?=\d)|(?<=W1)\.', '\u2024', protected)
        for match in re.finditer(r'[^.!?]+(?:[.!?]+|$)', protected):
            value = match[0].strip().replace('\u2024', '.')
            if WORD.search(value):
                start = match.start() + len(match[0]) - len(match[0].lstrip())
                yield positions[start], value


def lint(text, suffix='.md'):
    lines = prose_lines(text, suffix)
    flags = []
    def add(n, rule, kind, message):
        flags.append(Flag(n, rule, kind, message))
    all_text = '\n'.join(s for _, s in lines)
    seen_acronyms = set()
    defined = set()
    variants = set()
    numeric_styles = set()
    for n, s in lines:
        # Definitions apply in reading order, including expansion (ABC) on this line.
        defs = {}
        for m in re.finditer(r'([A-Za-z][A-Za-z -]{2,100})\s*\(([A-Z]{3,})\)', s):
            expansion = re.findall(r'[A-Za-z]+', m[1])
            initials = ''.join(w[0].upper() for w in expansion if w.lower() not in {'a', 'an', 'the', 'of', 'for', 'and', 'in'})
            if initials.endswith(m[2]):
                defs[m[2]] = m.start(2)
        for m in re.finditer(r'\b[A-Z]{3,}\b', s):
            token = m[0]
            if token in defs and m.start() >= defs[token]:
                defined.add(token)
            if token not in defined and token not in seen_acronyms:
                add(n, 'W1.7.3', 'acronym', f'Define {token} before use; proper names may be exceptions.')
            seen_acronyms.add(token)
        for pattern, rule, kind, message in [
            (r'\bdata is\b', 'W1.2.3', 'data', 'House style uses plural data; singular mass usage is also standard.'),
            (r'\be\.g\.(?!,)', 'W1.5.7', 'eg', 'House style: e.g., or write for example.'),
            ('—', 'W1.5.4', 'emdash', 'House style: replace the em dash with suitable punctuation.'),
            (r'\S {2,}\S', 'W1.5.9', 'spaces', 'Use one interword space outside literal text.'),
            (r'\d%', 'W1.6.2', 'percent', 'House SI style leaves a space before %.'),
        ]:
            if re.search(pattern, s, re.I):
                add(n, rule, kind, message)
        for m in re.finditer(r'\bpre-?trained\b', s, re.I):
            form = m[0].lower()
            if variants and form not in variants:
                add(n, 'W1.5.5', 'hyphen', 'Mixed pretrained/pre-trained; choose one spelling.')
            variants.add(form)
        forms = []
        if re.search(r'\b\d+(?:\.\d+)?e[+-]?\d+\b', s, re.I):
            forms.append('e')
        if re.search(r'10\s*\^\s*\{?[−-]?\d+', s):
            forms.append('power')
        for form in forms:
            if numeric_styles and form not in numeric_styles:
                add(n, 'W1.6.1', 'notation', 'Mixed e and power notation in prose; check consistency.')
            numeric_styles.add(form)
    sents = list(sentences(lines))
    passive_count = 0
    for n, s in sents:
        words = WORD.findall(s)
        if len(words) > 30:
            add(n, 'W1.1.4', 'long', f'{len(words)} words; inspect clause load, not just length.')
        if PASSIVE.search(s):
            passive_count += 1
            add(n, 'W1.3.2', 'passive', 'Possible passive: check whether the agent or object deserves focus.')
        if re.search(r'\b(?:perform(?:ed|s)?|conduct(?:ed|s)?|make|made|do|did|provide(?:d|s)?)\s+(?:(?:an?|the)\s+)?(?:\w+\s+){0,2}(?:\w+(?:tion|ment|ance)|analysis|comparison)\b', s, re.I):
            add(n, 'W1.2.2', 'nominal', 'Weak verb plus possible nominalization; try the action verb.')
        if re.search(r'\b(?:clearly|obviously|very|proves?)\b', s, re.I):
            add(n, 'W1.3.4', 'weasel', 'Inspect emphasis or proof language against the actual evidence.')
        if re.search(r'\bsignificantly\b', s, re.I) and not re.search(r'\b(?:p|test|tests|interval|intervals)\b', s, re.I):
            add(n, 'W1.3.4', 'significance', 'Significantly without a test cue in this sentence; verify evidence.')
        if re.match(r'[\s"“]*(?:this|it|which)\b', s, re.I):
            add(n, 'W1.2.4', 'referent', 'Check opener referent; this + noun can already be clear.')
        if re.match(r'[\s"“]*\d', s):
            add(n, 'W1.6.1', 'numeral', 'Recast a prose sentence that starts with a numeral.')
    counts = [len(WORD.findall(s)) for _, s in sents]
    stats = {'words': sum(counts), 'sentences': len(counts),
             'mean_length': round(sum(counts) / len(counts), 2) if counts else 0.0,
             'passive_percent': round(100 * passive_count / len(counts), 2) if counts else 0.0,
             'flags': len(flags)}
    return sorted(flags, key=lambda f: (f.line, f.kind)), stats


def safe_output(path):
    resolved = Path(path).resolve()
    reference = (ROOT / 'runs').resolve()
    if resolved == reference or reference in resolved.parents:
        raise ValueError('refusing --out under runs/ (including symlinks)')
    return resolved


def report(path, flags, stats):
    rows = [f'# Prose review: {path}', '', 'Heuristic prompts; a flag is not a demonstrated grammar error.', '',
            '```json', json.dumps(stats, sort_keys=True), '```', '', '| Line | Rule | Kind | Review prompt |', '|---:|---|---|---|']
    rows.extend(f'| {f.line} | {f.rule} | {f.kind} | {f.message} |' for f in flags)
    return '\n'.join(rows) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--stats', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT / 'work/writing/lint.md')
    parser.add_argument('--max-flags', type=int, default=10)
    args = parser.parse_args(argv)
    if args.max_flags < 0:
        parser.error('--max-flags must be nonnegative')
    try:
        out = safe_output(args.out)
        if out == args.input.resolve():
            raise ValueError('input and output must differ')
        text = args.input.read_text(encoding='utf-8')
        flags, stats = lint(text, args.input.suffix.lower())
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report(args.input, flags, stats), encoding='utf-8')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.stats:
        print(json.dumps(stats, sort_keys=True))
    print(f'{len(flags)} flags; budget {args.max_flags}; report: {out}')
    return int(len(flags) > args.max_flags)

if __name__ == '__main__':
    raise SystemExit(main())
