#!/usr/bin/env python3
"""Read, run and record tutorial lessons in the terminal. No network is used to read lessons."""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import time
import tty
from typing import NamedTuple

try:
    from rich.console import Console, Group
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.text import Text
except ImportError:
    raise SystemExit('The lesson runner needs rich. Use .venv/bin/python code/research/lesson.py.')

# Import the existing scaffold, including when loaded by a test with importlib.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import start as starter

ROOT = Path(__file__).resolve().parents[2]
HELP = 'n next · p previous · g go · r run · l log · t notes · c check · f figures · m math · ? help · q quit'
CONSOLE = Console(highlight=False)


class Section(NamedTuple):
    title: str
    text: str


class Fence(NamedTuple):
    language: str
    body: str
    start: int
    end: int


def fences(text):
    """Respect fence length, tildes and heredocs containing shorter backticks."""
    opened = None
    offset = 0
    for line in text.splitlines(keepends=True):
        if opened is None:
            m = re.match(r'^ {0,3}(`{3,}|~{3,})([^\n]*)\n?$', line)
            if m:
                opened = (m[1], m[2].strip(), offset, offset + len(line))
        elif re.fullmatch(r' {0,3}' + re.escape(opened[0][0]) + '{' + str(len(opened[0])) + r',}\s*', line):
            yield Fence(opened[1], text[opened[3]:offset], opened[2], offset + len(line))
            opened = None
        offset += len(line)


def split_sections(text):
    spans = list(fences(text))
    starts = [m.start() for m in re.finditer(r'^#{2,3} .+$', text, re.M)
              if not any(f.start <= m.start() < f.end for f in spans)]
    boundaries = sorted(set([0] + starts + [len(text)]))
    result = []
    for a, b in zip(boundaries, boundaries[1:]):
        body = text[a:b].strip()
        if body:
            title = body.splitlines()[0].lstrip('# ').strip()
            result.append(Section(title, body))
    return result


def lesson_id(path):
    stem = path.stem
    if stem == '00_foundations_ai_ml_deep_learning':
        return 'ch00'
    if stem == '00b_diagnostic':
        return 'day0/diagnostic'
    m = re.match(r'(\d{2}[bc]?)_', stem)
    if m and m[1] != '00':
        return 'ch' + m[1]
    m = re.match(r'00_phd_research_(\d)_', stem)
    if m:
        return 'phd/' + m[1]
    if stem == '00_primer_phd_research':
        return 'phd/primer'
    if stem == '00_git_and_github_for_research':
        return 'day0/git'
    return 'day0/' + re.sub(r'^00_', '', stem).lower()


def linked_lessons(text, root):
    for m in re.finditer(r'\]\(([^\s)#]+\.md)(?:#[^)]*)?\)', text):
        path = (root / 'tutorial' / m[1]).resolve()
        if path.parent == (root / 'tutorial').resolve() and path.is_file():
            yield lesson_id(path), path


def catalogue(root):
    text = (root / 'tutorial/00_START_HERE.md').read_text()
    for relative in re.findall(r'\]\(([^\s)#]+\.md)(?:#[^)]*)?\)', text):
        path = (root / 'tutorial' / relative).resolve()
        if path.parent == (root / 'tutorial').resolve() and not path.is_file():
            raise ValueError(f'Catalogued lesson is missing: {relative}. Restore the file or update the hub; historical progress is retained.')
    return dict(linked_lessons(text, root))


def work_path(root, identifier):
    today = datetime.now().date().isoformat()
    # The diagnostic is dated per sitting: work/diagnostic/YYYY-MM-DD (same as `start.py diagnostic`).
    kind = 'diagnostic' if identifier == 'day0/diagnostic' else identifier
    relative = starter.destination(kind, None, today)
    return safe_path(root / 'work', relative)


def safe_path(base, relative):
    path = base / relative
    if base.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
        raise ValueError('Files must stay inside the lesson work directory.')
    return path


def now():
    return datetime.now(timezone.utc).isoformat()


def load_progress(folder):
    path = safe_path(folder, '.progress.json')
    if not path.exists():
        return {'section': 0, 'read': [], 'runs': [], 'check': None, 'created': now()}
    try:
        state = json.loads(path.read_text())
        if not isinstance(state, dict) or type(state.get('section')) is not int:
            raise ValueError('invalid section')
        if not isinstance(state.get('read'), list) or not isinstance(state.get('runs'), list):
            raise ValueError('invalid history')
        if any(type(i) is not int for i in state['read']):
            raise ValueError('invalid read indices')
        if state.get('check') is not None and not isinstance(state['check'], dict):
            raise ValueError('invalid check')
        if not isinstance(state.get('check_history', []), list):
            raise ValueError('invalid check history')
        if not isinstance(state.get('revision_history', []), list):
            raise ValueError('invalid revision history')
        version = state.get('version')
        if 'version' in state and (type(version) is not int or version != 2):
            raise ValueError('unknown progress version')
        if version == 2:
            manifest = state.get('section_manifest')
            if not isinstance(manifest, list) or not manifest or any(
                    not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for v in manifest):
                raise ValueError('invalid section manifest')
        return state
    except (ValueError, TypeError) as error:
        raise ValueError(f'Cannot read {path}: {error}. Keep a backup before repairing it.') from error


def section_identity(section):
    """Conservative content identity: edits require revisiting, never a guessed match."""
    return hashlib.sha256(section.text.encode('utf-8')).hexdigest()


def reconcile_progress(state, sections, existing=True):
    """Bind numeric navigation to a saved content manifest, without writing files.

    Legacy indices have no historical identity. Keep their full record and start
    again. A changed manifest permits only one-to-one exact content matches.
    """
    manifest = [section_identity(s) for s in sections]
    previous = state.get('section_manifest')
    notice = ''
    if state.get('version') != 2:
        if existing:
            state['legacy_progress'] = copy.deepcopy(state)
            notice = ('Older progress stores only section numbers; its historical section '
                      'identity is unknown. Starting at section 1 with fresh read coverage. '
                      'The original record is retained in legacy_progress; use g or --section '
                      'to choose your place after reviewing the course.')
        state['section'], state['read'] = 0, []
    elif previous != manifest:
        # Duplicate content is ambiguous even if its heading looks distinctive.
        matches = {i: manifest.index(v) for i, v in enumerate(previous)
                   if previous.count(v) == 1 and manifest.count(v) == 1}
        snapshot = copy.deepcopy({k: v for k, v in state.items() if k != 'revision_history'})
        old_index = state['section']
        state['section'] = matches.get(old_index, 0)
        state['read'] = sorted({matches[i] for i in state['read'] if i in matches})
        if old_index not in matches:
            notice = ('Saved section is missing, edited, or ambiguous after a course revision. '
                      'Starting at section 1; no historical identity was guessed. '
                      'The previous record is retained in revision_history; use g or --section '
                      'to choose your place.')
        else:
            notice = 'Course revised: your place and read coverage were matched by exact section content.'
        # Keep all unmatched records, including old indices and their manifest.
        state.setdefault('revision_history', []).append(snapshot)
    elif (not 0 <= state['section'] < len(manifest)
          or any(not 0 <= i < len(manifest) for i in state['read'])):
        state.setdefault('revision_history', []).append(
            copy.deepcopy({k: v for k, v in state.items() if k != 'revision_history'}))
        if not 0 <= state['section'] < len(manifest):
            state['section'] = 0
            notice = 'Saved section number is stale. Starting at section 1; the previous record is retained in revision_history.'
        else:
            notice = ('Saved read coverage contains stale section numbers. Excluding them '
                      'from the active count; the previous record is retained in revision_history.')
    state['version'], state['section_manifest'] = 2, manifest
    state['read'] = sorted({i for i in state['read'] if 0 <= i < len(manifest)})
    return notice


def save_progress(folder, state):
    path = safe_path(folder, '.progress.json')
    state['updated'] = now()
    with tempfile.NamedTemporaryFile(mode='w', dir=folder, delete=False) as stream:
        json.dump(state, stream, indent=2)
        temp = stream.name
    os.replace(temp, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def definition_paths(root, relative):
    """Enumerate authored inputs, never ignored runtime caches or learner work."""
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        return [relative]
    if (root / '.git').exists():
        try:
            result = subprocess.run(['git', 'ls-files', '--cached', '--others',
                                     '--exclude-standard', '-z', '--', ':(literal)' + relative],
                                    cwd=root, capture_output=True, check=True)
        except subprocess.CalledProcessError as error:
            raise ValueError('Cannot enumerate authored readiness definitions.') from error
        return sorted(set(p for p in result.stdout.decode().split('\0') if p))
    # Portable copies and synthetic fixtures may have no Git metadata.
    path = root / relative
    if not path.is_dir() or path.is_symlink():
        return [relative] if path.exists() or path.is_symlink() else []
    return sorted(p.relative_to(root).as_posix() for p in path.rglob('*')
                  if (p.is_file() or p.is_symlink()) and not any(
                      part.startswith('.') or part == '__pycache__'
                      for part in p.relative_to(path).parts))


def definition_digest(root, paths):
    entries, available = [], True
    for relative in sorted(set(paths)):
        path = root / relative
        # Do not follow author-source symlinks into private data or external code.
        resolved = path.resolve()
        parts = resolved.relative_to(root.resolve()).parts if resolved.is_relative_to(root.resolve()) else ()
        authored = bool(parts and parts[0] in ('code', 'runs', 'courses', 'prereq'))
        config = relative in ('pytest.ini', 'Makefile', 'requirements.txt')
        if (Path(relative).is_absolute() or '..' in Path(relative).parts
                or path.is_symlink() or not (authored or config)):
            entries.append([relative, 'unavailable'])
            available = False
        elif not path.is_file():
            entries.append([relative, 'missing'])
            available = False
        else:
            entries.append([relative, hashlib.sha256(path.read_bytes()).hexdigest()])
    return fingerprint(entries), available


def readiness_snapshot(root):
    # Broad scope deliberately covers imported helpers and saved test definitions,
    # instead of pretending to infer a shell/Python dependency closure.
    paths = definition_paths(root, 'code')
    paths += [p for p in ('pytest.ini', 'Makefile', 'requirements.txt') if (root / p).exists()]
    digest, available = definition_digest(root, paths)
    return {'sha256': digest, 'available': available}


def status(folder, sections, identifier, source, root, readiness=None):
    count = len(sections)
    if not (folder / '.progress.json').exists():
        return 'in progress (section 1/%s)' % count if (folder / 'log.md').exists() else 'not started'
    state = load_progress(folder)
    notice = reconcile_progress(state, sections)
    current, reason = completion_status(state, completion_binding(identifier, source, root, readiness))
    if current:
        return 'done-when passed (current verified)' + (' · resume needs review' if notice else '')
    progress = f'in progress (section {state["section"] + 1}/{count})'
    if reason:
        return progress + ' · ' + reason
    return progress + (' · resume needs review' if notice else '')


def reader_path(root, lessons):
    """Read an explicit Path/Track field; weekly Read columns preserve prerequisite order."""
    selected = None
    for name in ('journal.md', 'README.md'):
        p = root / 'work' / name
        if p.exists():
            matches = re.findall(r'^\s*(?:Study path|Path|Track)\s*:\s*(?:(?:Path|Track)\s+)?([ABCDMR])\b', p.read_text(), re.M | re.I)
            if matches:
                selected = matches[-1].upper()
                break
    if not selected:
        return list(lessons)
    guide = (root / 'tutorial/38_study_guide.md').read_text()
    section = next((s.text for s in split_sections(guide)
                    if re.match(r'(?:Path|Track) ' + selected + r':', s.title)), '')
    # Take only the weekly reading column, not links to prerequisites or optional side trips.
    reading = '\n'.join(line.split('|')[2] for line in section.splitlines()
                        if re.match(r'^\|\s*\d', line) and len(line.split('|')) > 3)
    ordered = list(dict.fromkeys(key for key, _ in linked_lessons(reading, root) if key in lessons))
    if not ordered:
        raise ValueError(f'No weekly reading rows found for Path/Track {selected}.')
    return ordered


def field(log, name):
    """Accept the scaffold or chapter field spelling, but reject unfilled placeholders."""
    pattern = r'^\s*(?:[-*] )?\**' + re.escape(name) + r'(?:\s*\([^\n]*?\))?[ \t]*\**:\**[ \t]*([^\n]*)'
    values = re.findall(pattern, log, re.M | re.I)
    if not values:
        return ''
    value = values[-1].strip()
    if not value or '__' in value or value.lower() in ('todo', 'tbd', '...', 'hit / near / miss'):
        return ''
    return value


def prediction_prompt(sections):
    """Return only the question, never the surrounding measured result or hypothesis."""
    for i, section in enumerate(sections):
        # Day 0 can put its prediction in the introduction, before the Do heading.
        prose = section.text
        for f in reversed(list(fences(prose))):
            prose = prose[:f.start] + '\n' + prose[f.end:]
        paragraphs = re.split(r'\n\s*\n', prose)
        # Prefer a direct question or filled-in prediction form over general discussion.
        paragraphs.sort(key=lambda p: 0 if re.match(r'^(?:Predict:|Prediction:)', p.replace('**', '').strip()) else 1)
        for paragraph in paragraphs:
            clean = paragraph.replace('**', '')
            if re.search(r'\b[Pp]redict(?:ion)?\b', clean) and (
                    '🧠' in section.title or '🔬' in section.title or re.search(r'\bbefore\b', clean, re.I)):
                # Start at Predict/Prediction, rather than printing an earlier answer.
                match = re.search(r'\b[Pp]redict(?:ion)?\b', clean)
                prompt = clean[match.start():].strip()
                if re.fullmatch(r'Prediction: _+ \(write it in your log before continuing\)', prompt):
                    continue
                return i, prompt
    for i, section in enumerate(sections):
        if '🧠' in section.title or '🔬' in section.title:
            return i, 'Predict the experiment’s outcome. Write your direction, threshold and scope in log.md.'
    return len(sections), ''


def gate(sections, index, folder):
    first, prompt = prediction_prompt(sections)
    log = safe_path(folder, 'log.md')
    if index >= first and not field(log.read_text() if log.exists() else '', 'Prediction'):
        return prompt + '\n\nWrite a non-empty Prediction field in log.md before continuing. Press l to edit, then n to retry.'
    return None


# Deliberately small conversion table. Unsupported commands remain literal source.
LATEX = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ',
    'epsilon': 'ε', 'varepsilon': 'ϵ', 'zeta': 'ζ', 'eta': 'η',
    'theta': 'θ', 'vartheta': 'ϑ', 'iota': 'ι', 'kappa': 'κ',
    'lambda': 'λ', 'mu': 'μ', 'nu': 'ν', 'xi': 'ξ',
    'pi': 'π', 'varpi': 'ϖ', 'rho': 'ρ', 'varrho': 'ϱ',
    'sigma': 'σ', 'varsigma': 'ς', 'tau': 'τ', 'upsilon': 'υ',
    'phi': 'φ', 'varphi': 'ϕ', 'chi': 'χ', 'psi': 'ψ', 'omega': 'ω',
    'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ',
    'Xi': 'Ξ', 'Pi': 'Π', 'Sigma': 'Σ', 'Upsilon': 'Υ',
    'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω',
    'sum': '∑', 'prod': '∏', 'sqrt': '√', 'cdot': '·', 'times': '×',
    'leq': '≤', 'geq': '≥', 'infty': '∞', 'partial': '∂', 'nabla': '∇',
    'neq': '≠', 'approx': '≈', 'in': '∈', 'notin': '∉', 'to': '→',
    'pm': '±', 'mp': '∓', 'odot': '⊙', 'top': 'ᵀ', 'ell': 'ℓ',
}
SUPER = dict(zip('0123456789+-=()in', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ'))
SUB = dict(zip('0123456789+-=()aehijklmnoprstuvx', '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ'))


def latex_unicode(source):
    text = source
    for _ in range(8):
        updated = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', lambda m: f'({m[1]})/({m[2]})', text)
        updated = re.sub(r'\\(?:mathbf|mathrm|text)\{([^{}]*)\}', r'\1', updated)
        if updated == text:
            break
        text = updated
    text = re.sub(r'\\([A-Za-z]+)', lambda m: LATEX.get(m[1], m[0]), text)
    def script(m):
        table = SUPER if m[1] == '^' else SUB
        value = m[2] if m[2] is not None else m[3]
        return ''.join(table[c] for c in value) if all(c in table for c in value) else m[0]
    return re.sub(r'([_^])(?:\{([^{}]*)\}|([A-Za-z0-9+\-=]))', script, text)


def renderables(text, unicode_math=False):
    # Keep shell variables and dollar signs inside fences and inline code intact.
    math = re.compile(r'(?<!\\)\$\$([\s\S]*?)(?<!\\)\$\$|(?<![\\$])\$([^$\n]+)(?<!\\)\$(?!\$)')
    protected = [(f.start, f.end) for f in fences(text)]
    protected += [(m.start(), m.end()) for m in re.finditer(r'`+[^`\n]*`+', text)]
    masked = list(text)
    for a, b in protected:
        masked[a:b] = ' ' * (b - a)
    cursor = 0
    for m in math.finditer(''.join(masked)):
        if any(a <= m.start() < b for a, b in protected):
            continue
        if m.start() > cursor:
            yield Markdown(text[cursor:m.start()])
        source = m[1] if m[1] is not None else m[2]
        yield Panel(Text(latex_unicode(source) if unicode_math else source, style='dim'), title='Math · Unicode' if unicode_math else 'Math · LaTeX')
        cursor = m.end()
    if cursor < len(text):
        yield Markdown(text[cursor:])


def show(text, unicode_math=False, page=False):
    width, height = shutil.get_terminal_size((88, 24))
    stream = io.StringIO()
    console = Console(file=stream, width=width, force_terminal=sys.stdout.isatty(), color_system='256', record=True)
    console.print(Group(*renderables(text, unicode_math)))
    rendered = console.export_text(styles=sys.stdout.isatty())
    if page and sys.stdin.isatty() and sys.stdout.isatty() and rendered.count('\n') > height - 4 and shutil.which('less'):
        # Ctrl-C inside the pager belongs to less (it cancels a search); the runner ignores it here
        # so the reader is never dropped with a traceback. q leaves the pager.
        rendered += '\n' + '─' * min(width, 60) + '\n(space: page down · b: back · q: return to the lesson keys)\n'
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            subprocess.run(['less', '-R', '-F', '-X'], input=rendered, text=True)
        finally:
            signal.signal(signal.SIGINT, previous)
    else:
        print(rendered, end='')


class RunBlock(NamedTuple):
    command: str
    expected: str
    spark: bool
    context: str


def run_blocks(text):
    blocks = list(fences(text))
    previous = 0
    for i, block in enumerate(blocks):
        before = text[previous:block.start]
        previous = block.end
        if block.language not in ('bash', 'sh', 'shell'):
            continue
        next_block = blocks[i + 1] if i + 1 < len(blocks) else None
        after = text[block.end:next_block.start] if next_block else ''
        labels = re.findall(r'\[run (here|on the Spark)\]', before)
        # Some chapters label the reference output, immediately after the command.
        if not labels and next_block and next_block.language == 'text':
            labels = re.findall(r'\[run (here|on the Spark)\]', after)
        if not labels:
            continue
        expected = next_block.body if next_block and next_block.language == 'text' else ''
        yield RunBlock(block.body, expected, labels[-1] == 'on the Spark', before + after)


def numeric_diff(expected, actual):
    pattern = r'(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])'
    left, right = re.findall(pattern, expected), re.findall(pattern, actual)
    if not expected:
        return 'No pasted output to compare.'
    if not left and not right:
        return 'Text: same' if expected.strip() == actual.strip() else 'Text: different (no numeric tokens)'
    lines = ['Numeric comparison (tokens in output order):']
    for i in range(min(max(len(left), len(right)), 24)):
        a = left[i] if i < len(left) else 'missing'
        b = right[i] if i < len(right) else 'missing'
        verdict = 'different'
        if a != 'missing' and b != 'missing':
            x, y = float(a), float(b)
            if x == y:
                verdict = 'same'
            elif math.isfinite(x) and math.isfinite(y) and abs(y - x) <= abs(x) * .1:
                verdict = 'within 10 %'
        lines.append(f'  {i + 1}: {a} → {b}: {verdict}')
    if len(left) != len(right):
        lines.append(f'Numeric token counts differ: reference {len(left)}, run {len(right)}.')
    if max(len(left), len(right)) > 24:
        lines.append('Showing the first 24 numeric tokens; keep the full raw output for review.')
    return '\n'.join(lines)


def risk_reason(block):
    text = block.command + '\n' + block.context
    reasons = []
    if block.spark or re.search(r'flock|\.gpu\.lock|--(?:device\s+)?cuda|\bGPU\b|torchrun|nvidia-smi', text, re.I):
        reasons.append('GPU/remote work: use the shared lock and a timeout')
    long = False
    for amount, unit in re.findall(r'\btimeout\s+(\d+(?:\.\d+)?)([smhd]?)\b', text):
        long |= float(amount) * {'': 1, 's': 1, 'm': 60, 'h': 3600, 'd': 86400}[unit] > 600
    long |= bool(re.search(r'\b(?:[2-9]\d|1[1-9])\s*(?:min|minutes)\b|\b\d+\s*hours?\b', text))
    if long:
        reasons.append('This block may exceed 10 minutes')
    return '; '.join(reasons)


def execution_command(block):
    if not block.spark:
        return block.command
    remote = 'cd ~/file.transformer && export OMP_NUM_THREADS=4 PATH="$HOME/file.transformer/.venv/bin:$PATH"; ' + block.command
    return 'ssh learner@192.0.2.11 ' + shlex.quote('bash -lc ' + shlex.quote(remote))


def confirm(prompt):
    try:
        return input(prompt + ' [y/N] ').strip().lower() == 'y'
    except EOFError:
        return False


def stop_group(proc, grace=3.0):
    """Stop a child that was started in its own session, and every process still in its group.

    SIGTERM goes to the whole group, and the group gets `grace` seconds to finish. The direct child leaving
    is not the end of the group: a descendant that ignores SIGTERM stays in it after the shell that started
    it has gone. SIGKILL goes to whatever remains when the time is up.

    The direct child is looked at and not collected until the last group signal has been sent (waitid with
    WNOWAIT). A child that has ended and is not collected keeps its process number, and that number is also
    the group's. While it is kept, no unrelated process or group can be given it, so the signals sent here
    cannot reach a stranger. For the same reason nothing is sent when the caller has already collected the
    child. Signal 0 cannot count the members that are left, because it also answers for a leader that has
    ended and is not collected; the other members are counted from /proc (Linux)."""
    def leader_ended():                 # look, do not collect
        return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None

    if proc.returncode is not None:     # already collected: the number is no longer reserved for this group
        return
    try:
        leader_ended()
    except ChildProcessError:           # collected by a call that Popen did not see: the same case
        proc.wait()                     # Popen records that the child is gone
        return

    def other_members():
        count = 0
        for entry in os.listdir('/proc'):
            if not entry.isdigit() or int(entry) == proc.pid:
                continue
            try:
                with open(f'/proc/{entry}/stat', 'rb') as stream:
                    stat = stream.read()
            except OSError:             # the process ended between the listing and the read
                continue
            # After the command name, which is in parentheses and may hold spaces: state, parent, group.
            state, _, group = stat[stat.rindex(b')') + 2:].split()[:3]
            if int(group) == proc.pid and state != b'Z':
                count += 1
        return count

    def finished():
        return leader_ended() and other_members() == 0

    os.killpg(proc.pid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while not finished() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not finished():
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()                         # collected last, after every group signal


def execute(command, root, raw):
    env = dict(os.environ, OMP_NUM_THREADS='4', PATH=str(root / '.venv/bin') + os.pathsep + os.environ.get('PATH', ''))
    raw.parent.mkdir(parents=True, exist_ok=True)
    output = []
    # A process group lets Ctrl-C stop the whole pipeline, including grandchildren.
    with raw.open('w') as stream:
        proc = subprocess.Popen(['bash', '-o', 'pipefail', '-c', command], cwd=root, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors='replace', start_new_session=True)
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                stream.write(line)
                stream.flush()
                output.append(line)
            code = proc.wait()
        except KeyboardInterrupt:
            stop_group(proc)
            code = 130
            print('\nRun interrupted; raw output retained.')
        finally:
            proc.stdout.close()
    return code, ''.join(output)


def run_section(section, index, folder, state, root, yes=False, spark=False):
    blocks = list(run_blocks(section.text))
    if not blocks:
        print('No labelled shell blocks in this section.')
        return 0
    result = 0
    for k, block in enumerate(blocks, 1):
        command = execution_command(block)
        CONSOLE.print(Syntax(command, 'bash', word_wrap=True))
        if block.spark and not spark:
            print('Spark block shown only. Reopen with --spark to enable it.')
            continue
        reason = risk_reason(block)
        if reason:
            print(reason + '. An explicit y is required; --yes does not approve this block.')
        if (reason or not yes) and not confirm('Run this block?'):
            continue
        raw = safe_path(folder, f'raw/{index + 1}-{k}.txt')
        # Retain previous runs while keeping the first-run filename predictable.
        if raw.exists():
            raw = safe_path(folder, f'raw/{index + 1}-{k}-{datetime.now().strftime("%Y%m%dT%H%M%S%f")}.txt')
        code, actual = execute(command, root, raw)
        print(numeric_diff(block.expected, actual))
        state['runs'].append({'section': index, 'section_id': section_identity(section), 'block': k, 'at': now(), 'returncode': code, 'raw': str(raw.relative_to(folder))})
        save_progress(folder, state)
        result = result or code
    return result


def done_command(sections, root, identifier):
    # Prefer the Build check; some courses keep the actual done-when in Act.
    ordered = [s for s in sections if '🛠' in s.title] + [s for s in sections if '🛠' not in s.title]
    for section in ordered:
        for f in fences(section.text):
            if f.language == 'bash' and re.search(r'done[ -]when', section.text[:f.start], re.I):
                return f.body
    index = root / 'work/chapters/README.md'
    if index.exists():
        match = re.search(r'^- ' + re.escape(identifier) + r':.*$', index.read_text(), re.M)
        if match:
            tail = re.split(r'done[ -]when', match[0], flags=re.I)[-1]
            for command in re.findall(r'`([^`]+)`', tail):
                if re.match(r'(?:OMP_|\.venv/|python |test |bash )', command):
                    return command
    return None


def check_block(sections, command):
    containing = next((s.text for s in sections if command in s.text), '')
    prefix = containing.split(command)[0]
    labels = re.findall(r'\[run (here|on the Spark)\]', prefix)
    return RunBlock(command, '', bool(labels and labels[-1] == 'on the Spark'), prefix)


def shell_source_is_literal(source):
    """Conservatively reject expansion in raw shell text before shlex decoding.

    Single quotes protect every character. Double/unquoted expansion and
    escaped expansion markers are not accepted: shlex is not a shell expansion
    engine and does not preserve all of those escape semantics. No evaluation
    or substitution is attempted here.
    """
    quote, index = None, 0
    while index < len(source):
        char = source[index]
        if quote == "'":
            if char == "'":
                quote = None
            index += 1
            continue
        if char == '\\':
            if index + 1 == len(source) or source[index + 1] in '$`\n\r':
                return False
            index += 2
            continue
        if char in '$`':
            return False
        if quote == '"':
            if char == '"':
                quote = None
        elif char in "'\"":
            quote = char
        elif char in '*?[]{}~' or source[index:index + 2] in ('<(', '>('):
            return False
        index += 1
    return quote is None


def python_definition_inputs(source):
    """Inspect Python literals without execution or shell expansion rules."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return [], False
    roots = ('code', 'runs', 'courses', 'prereq')
    paths, supported = set(), True
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        candidate = Path(node.value)
        if not candidate.parts or candidate.parts[0] not in roots:
            continue
        # Python string contents are literal, including $, brackets and regex
        # metacharacters. Construction surrounding an author-root literal is
        # not a known filename: do not infer its dependencies from that prefix.
        parent = parents.get(node)
        if len(candidate.parts) == 1 or isinstance(parent, ast.Attribute):
            supported = False
        while parent is not None and not isinstance(parent, ast.stmt):
            if isinstance(parent, (ast.BinOp, ast.JoinedStr)):
                supported = False
            if (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute)
                    and parent.func.attr in ('join', 'joinpath', 'format', 'replace')):
                supported = False
            parent = parents.get(parent)
        paths.add(candidate.as_posix())
    return sorted(paths), supported


def explicit_definition_inputs(command):
    """Recognize literal repository inputs without expanding shell syntax."""
    # Only a quoted, literal delimiter with a complete closing line is supported.
    # Remove inline source before shell tokenization: Python quotes/comments are
    # not shell syntax. The original command (including the body) is hashed.
    shell, bodies = command or '', []
    if '__LESSON_LITERAL_STDIN__' in shell:
        return [], False
    heredoc = re.compile(r"(?m)^([^\n]*?)<<(['\"])([A-Za-z_][A-Za-z0-9_]*)\2[ \t]*(?:#[^\n]*)?\n")
    while match := heredoc.search(shell):
        closing = re.search(r'(?m)^' + re.escape(match[3]) + r'$(?:\n|\Z)', shell[match.end():])
        if closing is None:
            return [], False
        end = match.end() + closing.end()
        bodies.append(shell[match.end():match.end() + closing.start()])
        shell = shell[:match.start()] + match[1] + ' __LESSON_LITERAL_STDIN__\n' + shell[end:]
    if '<<' in shell:
        return [], False
    try:
        lexer = shlex.shlex(shell, posix=True, punctuation_chars=';&|<>')
        lexer.whitespace_split = True
        lexer.commenters = ''
        words = list(lexer)
    except ValueError:
        return [], False
    roots = ('code', 'runs', 'courses', 'prereq')
    paths, supported = set(), True
    python_arguments = set()
    for index, word in enumerate(words):
        if index in python_arguments:
            continue
        executable = Path(word).name
        if not re.fullmatch(r'python(?:\d+(?:\.\d+)?)?', executable):
            continue
        cursor = index + 1
        while cursor < len(words) and words[cursor].startswith('-'):
            if words[cursor] == '-c':
                if cursor + 1 == len(words):
                    supported = False
                else:
                    python_arguments.add(cursor + 1)
                    bodies.append(words[cursor + 1])
                break
            if words[cursor] in ('-', '-m'):
                break
            cursor += 1
    # Python -c source must be shell-literal in the original text. Once shlex
    # removes quotes, an AST alone cannot distinguish substituted source from
    # a literal metacharacter filename. Quoted heredoc bodies were removed above.
    if python_arguments and not shell_source_is_literal(shell):
        return [], False
    for body in bodies:
        inputs, known = python_definition_inputs(body)
        paths.update(inputs)
        supported = supported and known
    def add(value):
        nonlocal supported
        candidate = Path(value)
        if candidate.parts and candidate.parts[0] in roots:
            # Path removes leading ./ segments; never collapse .. traversal.
            if any(c in value for c in '$`*?[]\\'):
                supported = False
            paths.add(candidate.as_posix())
            return True
        return False
    for index, word in enumerate(words):
        if index in python_arguments:
            continue
        value = word.split('=', 1)[-1] if '=' in word and not any(c.isspace() for c in word) else word
        if add(value):
            continue
        # Quoted literal paths embedded in an inline checker are definitions too.
        quoted = list(re.finditer(r"(['\"])((?:\./)*(?:code|runs|courses|prereq)/[^'\"]+)\1", word))
        masked = list(word)
        for match in quoted:
            add(match[2])
            masked[match.start():match.end()] = ' ' * (match.end() - match.start())
        for match in re.finditer(r'(?<![\w./-])(?:\./)*(?:code|runs|courses|prereq)/[\w./-]+', ''.join(masked)):
            add(match[0])
        if any(c in word for c in '$`*?[]\\') and re.search(r'(?:code|runs|courses|prereq)/', word):
            supported = False
    # A visible checker script outside these roots cannot be silently omitted.
    # Keep execution policy separate: this only limits completion certification.
    for index, word in enumerate(words):
        if index in python_arguments:
            continue
        executable = Path(word).name
        if not (re.fullmatch(r'python(?:\d+(?:\.\d+)?)?', executable) or executable in ('bash', 'sh')):
            continue
        cursor = index + 1
        while cursor < len(words) and words[cursor].startswith('-'):
            if (executable in ('bash', 'sh') and not words[cursor].startswith('--')
                    and 'c' in words[cursor][1:]):
                # Nested shell source is a separate language and dependency
                # scope. Certifying it requires recursive shell recognition.
                supported = False
                break
            if words[cursor] == '-':
                # Python's stdin marker is not an option or a file dependency.
                # Certify only the bounded literal heredoc recognized above.
                if (executable in ('bash', 'sh') or cursor + 1 == len(words)
                        or words[cursor + 1] != '__LESSON_LITERAL_STDIN__'):
                    supported = False
                break
            if words[cursor] in ('-c', '-m'):
                # Inline source is in the command hash; pytest's authored inputs
                # are in the code inventory. Other module resolution is unknown.
                if words[cursor] == '-m' and (cursor + 1 == len(words) or words[cursor + 1] != 'pytest'):
                    supported = False
                break
            cursor += 1
        else:
            if cursor < len(words) and not add(words[cursor]):
                supported = False
    return sorted(paths), supported


def completion_binding(identifier, source, root, readiness=None):
    """Version the local lesson and authored readiness definition, not learner data."""
    readiness = readiness if readiness is not None else readiness_snapshot(root)
    text = source.read_text()
    sections = split_sections(text)
    command = done_command(sections, root, identifier)
    block = check_block(sections, command) if command else None
    extra = []
    # Explicit inputs also cover ignored scripts and definitions outside code.
    # Paths below work/ and external paths are intentionally not read or hashed.
    inputs, supported = explicit_definition_inputs(command)
    for relative in inputs:
        extra.extend(definition_paths(root, relative) or [relative])
    extra_hash, available = definition_digest(root, extra)
    record = {'version': 1, 'lesson_id': identifier,
              'source': source.relative_to(root).as_posix(),
              'lesson_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
              'section_ids': [section_identity(s) for s in sections],
              'command': command, 'spark': bool(block and block.spark),
              'readiness_sha256': fingerprint([readiness['sha256'], extra_hash])}
    record['fingerprint'] = fingerprint(record)
    # A local snapshot cannot attest the definitions executed on the Spark.
    record['available'] = readiness['available'] and available and supported and command is not None and not record['spark']
    return record


def completion_status(state, binding):
    """Read-only interpretation: a historical pass is never upgraded by inference."""
    check = state.get('check')
    if not check:
        prior = any(isinstance(c, dict) and c.get('passed') is True for c in state.get('check_history', []))
        return False, 'prior passes retained; no current check record; verify again' if prior else ''
    if check.get('passed') is False:
        prior = any(isinstance(c, dict) and c.get('passed') is True
                    for c in state.get('check_history', []))
        return False, 'latest done-when failed' + ('; prior passes retained' if prior else '')
    recorded = check.get('completion')
    if (check.get('passed') is not True or type(check.get('returncode')) is not int
            or check.get('returncode') != 0 or not isinstance(recorded, dict)
            or type(recorded.get('version')) is not int or recorded.get('version') != 1
            or not isinstance(recorded.get('fingerprint'), str)
            or not re.fullmatch(r'[0-9a-f]{64}', recorded['fingerprint'])):
        return False, 'prior check retained; lesson/readiness version unknown; verify again'
    keys = ('version', 'lesson_id', 'source', 'lesson_sha256', 'section_ids',
            'command', 'spark', 'readiness_sha256')
    if any(k not in recorded for k in keys) or fingerprint({k: recorded[k] for k in keys}) != recorded['fingerprint']:
        return False, 'prior check retained; completion binding malformed; verify again'
    if check.get('command') != recorded.get('command'):
        return False, 'prior check retained; completion binding malformed; verify again'
    if recorded.get('stable_inputs') is not True:
        return False, 'prior pass retained; inputs changed or were unavailable during the check; verify again'
    if not binding['available']:
        return False, 'prior pass retained; current readiness definition missing or unavailable'
    if recorded.get('available') is True and recorded['fingerprint'] == binding['fingerprint']:
        return True, ''
    if recorded.get('lesson_id') != binding['lesson_id'] or recorded.get('source') != binding['source']:
        reason = 'lesson identity changed'
    elif recorded.get('command') != binding['command'] or recorded.get('spark') != binding['spark']:
        reason = 'readiness command or execution route changed'
    elif recorded.get('lesson_sha256') != binding['lesson_sha256']:
        reason = 'lesson content changed'
    else:
        reason = 'readiness definition changed'
    return False, 'prior pass retained; ' + reason + '; verify again'


def check_lesson(sections, identifier, folder, state, root, spark=False, source=None):
    command = done_command(sections, root, identifier)
    if not command:
        print('No runnable done-when command found. Read the Build and Act instructions.')
        return
    source = source if source is not None else catalogue(root)[identifier]
    before = completion_binding(identifier, source, root)
    if before['command'] != command or before['section_ids'] != [section_identity(s) for s in sections]:
        print('Lesson changed since this session opened. Reopen it before checking.')
        return
    block = check_block(sections, command)
    remote = block.spark
    CONSOLE.print(Syntax(execution_command(block), 'bash', word_wrap=True))
    if remote and not spark:
        print('Spark check shown only. Reopen with --spark to enable it.')
        return
    reason = risk_reason(block)
    if reason:
        print(reason)
        if not confirm('Run this check?'):
            return
    raw = safe_path(folder, 'raw/check-' + datetime.now().strftime('%Y%m%dT%H%M%S%f') + '.txt')
    code, _ = execute(execution_command(block), root, raw)
    try:
        after = completion_binding(identifier, source, root)
    except (OSError, ValueError):
        # Preserve the executed result even if the lesson disappears mid-check.
        after = None
    before['stable_inputs'] = bool(after and before['available'] and after['available']
                                   and before['fingerprint'] == after['fingerprint'])
    if state.get('check') is not None:
        state.setdefault('check_history', []).append(copy.deepcopy(state['check']))
    state['check'] = {'passed': code == 0, 'returncode': code, 'at': now(), 'command': command,
                      'raw': str(raw.relative_to(folder)), 'completion': before}
    save_progress(folder, state)
    verdict = 'PASS' if code == 0 else 'FAIL'
    print('Done-when: ' + verdict)
    _, reason = completion_status(state, after or before)
    if reason:
        print(reason)
    journal = safe_path(root / 'work', 'journal.md')
    with journal.open('a') as stream:
        stream.write(f'\n{now()} · {identifier} · done-when {verdict} · [log]({(folder / "log.md").relative_to(root / "work").as_posix()})\n')


def figure_text(path, width=80):
    try:
        from PIL import Image
    except ImportError:
        return str(path)
    try:
        with Image.open(path) as img:
            img = img.convert('RGBA')
            background = Image.new('RGBA', img.size, 'white')
            background.alpha_composite(img)
            img = background.convert('RGB')
            w = min(max(width, 1), img.width)
            h = max(2, round(img.height * w / img.width))
            h += h % 2
            img = img.resize((w, h))
            def colour(rgb):
                r, g, b = (round(c / 255 * 5) for c in rgb)
                return 16 + 36 * r + 6 * g + b
            return '\n'.join(''.join(f'\033[38;5;{colour(img.getpixel((x, y)))}m\033[48;5;{colour(img.getpixel((x, y + 1)))}m▀'
                                             for x in range(w)) + '\033[0m' for y in range(0, h, 2))
    except (OSError, ValueError):
        return str(path)


def figures(section, source):
    images = re.findall(r'!\[([^]]*)\]\(([^\s)]+)(?:\s+"[^"]*")?\)', section.text)
    if not images:
        print('No images in this section.')
        return
    for i, (caption, path) in enumerate(images, 1):
        print(f'{i}. {caption} — {path}')
    try:
        chosen = int(input('Figure number (Enter to return): ')) - 1
        if not 0 <= chosen < len(images):
            return
    except (ValueError, EOFError):
        return
    caption, path = images[chosen]
    if '://' in path:
        print(path)
    else:
        print(figure_text(source.parent / path, shutil.get_terminal_size().columns))
    print(caption)


def edit(folder, name):
    command = shlex.split(os.environ.get('EDITOR') or os.environ.get('VISUAL') or ('vim' if shutil.which('vim') else 'vi'))
    try:
        subprocess.run(command + [str(safe_path(folder, name))], check=False)
    except OSError as error:
        print(f'Cannot open the editor: {error}. Set EDITOR to a terminal editor.')


def key():
    if not sys.stdin.isatty():
        try:
            return input('lesson> ').strip().lower()[:1]
        except EOFError:
            return 'q'
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        # Keep a key typed just after the help line; TCSAFLUSH would discard it.
        tty.setraw(fd, when=termios.TCSANOW)
        value = sys.stdin.read(1)
        return 'q' if value in ('\x03', '\x04') else value.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def end_summary(sections, folder, state, root, identifier, source):
    log = (folder / 'log.md').read_text() if (folder / 'log.md').exists() else ''
    print(f'\nSections read: {len(set(state["read"]))}/{len(sections)} · Runs done: {len(state["runs"])}')
    current, reason = completion_status(state, completion_binding(identifier, source, root))
    print(f'Prediction scored: {bool(field(log, "Prediction score"))} · Current done-when passed: {current}')
    if reason:
        print(reason)
    for section in sections:
        if '📓' in section.title:
            show(section.text, page=True)
    relative = folder.relative_to(root).as_posix()
    print('MENTOR.md step 6: submit the critique prompt, log, abstract and result table to Claude or Codex; ask for a critique against code/research/rubric.md.')
    print(f'cat code/research/critique_prompt.md {shlex.quote(relative + "/log.md")} {shlex.quote(relative + "/speak/abstract.md")}')
    print('Attach your result table. Keep the critique and write your three-line response.')
    print(f'git add {shlex.quote(relative)} && git commit')


def open_lesson(identifier, source, args, root):
    sections = split_sections(source.read_text())
    if not sections:
        raise ValueError('Lesson has no sections.')
    folder = work_path(root, identifier)
    state = load_progress(folder)
    # Printing is read-only: inspection must not create a learner portfolio.
    if args.print_section is None and not (folder / 'log.md').exists():
        starter.start(identifier, root=root)
    notice = reconcile_progress(state, sections, (folder / '.progress.json').exists())
    if args.print_section is None:
        if notice:
            print(notice)
        _, reason = completion_status(state, completion_binding(identifier, source, root))
        if reason:
            print(reason)
    requested = next((v for v in (args.print_section, args.run_section, args.section) if v is not None), None)
    index = requested - 1 if requested is not None else state['section']
    if not 0 <= index < len(sections):
        raise ValueError(f'Section must be between 1 and {len(sections)}.')
    if args.print_section is not None or args.run_section is not None:
        blocked = gate(sections, index, folder)
        if blocked:
            print(blocked)
            return 2
        if args.print_section is not None:
            show(sections[index].text)
            return 0
        state['section'] = index
        return run_section(sections[index], index, folder, state, root, args.yes, args.spark)
    unicode_math = False
    while True:
        blocked = gate(sections, index, folder)
        if blocked:
            show(blocked)
        else:
            show(sections[index].text, unicode_math, page=True)
            if index not in state['read']:
                state['read'].append(index)
        state['section'] = index
        save_progress(folder, state)
        if not blocked and index == len(sections) - 1:
            end_summary(sections, folder, state, root, identifier, source)
        print(f'\n{identifier} · {index + 1}/{len(sections)} · {sections[index].title}')
        print(HELP)
        action = key()
        if action == 'q':
            return 0
        if action == 'l':
            edit(folder, 'log.md')
        elif action == 't':
            edit(folder, 'notes.md')
        elif action == 'n' and not blocked:
            index = min(index + 1, len(sections) - 1)
        elif action == 'p':
            index = max(index - 1, 0)
        elif action == 'g':
            for i, section in enumerate(sections, 1):
                print(f'{i}. {section.title}')
            try:
                value = int(input('Section: ')) - 1
                if 0 <= value < len(sections):
                    index = value
            except (ValueError, EOFError):
                pass
        elif action == 'm':
            unicode_math = not unicode_math
        elif action == '?':
            print(HELP + '\nIn less: Space scrolls; q returns to the lesson keys. Sections use 1-based numbers.')
            if sys.stdin.isatty():
                input('Enter to return: ')
        elif action in ('r', 'c', 'f'):
            # Checks and figures can reveal answers even from an earlier section.
            denied = gate(sections, len(sections) - 1 if action == 'c' else index, folder)
            if denied:
                print(denied)
            elif action == 'r':
                run_section(sections[index], index, folder, state, root, spark=args.spark)
            elif action == 'c':
                check_lesson(sections, identifier, folder, state, root, args.spark, source)
            else:
                figures(sections[index], source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lesson', help='list, next, ch07, day0/git, phd/2, or an ID from list')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--section', type=int)
    modes.add_argument('--print-section', type=int)
    modes.add_argument('--run-section', type=int)
    parser.add_argument('--yes', action='store_true', help='confirm ordinary local runs only')
    parser.add_argument('--spark', action='store_true', help='enable Spark blocks; each still needs y')
    parser.add_argument('--root', type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not (root / 'work').is_dir():
        print('TUI BLOCKED: run workdir first')
        return 2
    try:
        lessons = catalogue(root)
        if args.lesson == 'list':
            readiness = readiness_snapshot(root)
            for identifier, source in lessons.items():
                sections = split_sections(source.read_text())
                print(f'{identifier} · {status(work_path(root, identifier), sections, identifier, source, root, readiness)} · {source.stem}')
            return 0
        if args.lesson == 'next':
            route = reader_path(root, lessons)
            if not route:
                print('No current lessons on this path. Historical records are retained.')
                return 0
            readiness = readiness_snapshot(root)
            args.lesson = ''
            for identifier in route:
                state = load_progress(work_path(root, identifier))
                current, reason = completion_status(state, completion_binding(identifier, lessons[identifier], root, readiness))
                if not current:
                    args.lesson = identifier
                    if reason:
                        print(reason)
                    break
            if not args.lesson:
                print('Every lesson on this path has a current verified done-when pass.')
                return 0
            print('Next lesson: ' + args.lesson)
        if args.lesson not in lessons:
            raise ValueError('Unknown lesson. Run lesson.py list to see the IDs.')
        return open_lesson(args.lesson, lessons[args.lesson], args, root)
    except (OSError, ValueError) as error:
        print(f'Lesson error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # Progress is saved after every section; resume with the same command.
        print('\nInterrupted. Your place is saved; run the same command to resume.', file=sys.stderr)
        raise SystemExit(130)
    except BrokenPipeError:
        # Support list | head and --print-section | head without a traceback.
        sys.stdout = open(os.devnull, 'w')
        raise SystemExit(0)
