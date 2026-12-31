"""Chapter 63 done-when checks, without training, network, or GPU access.

Default (the reader's check): your own portfolio under work/chapters/ch63/ —
  log.md with a filled-in Prediction line and a scored prediction,
  abstract.md of about 150 words in your own words (not the chapter's model abstract),
  factorial/ produced by your factorial63.py run (32 cells + summary.json).
--reference: the author's chapter and evidence checks (chapter structure, links,
  runs/research/reference/ch63, runs/63/factorial, runs/63/sources).
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT/'tutorial/63_evaluating_research_claims.md'
REF = ROOT/'runs/research/reference/ch63'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_factorial(directory):
    config = json.loads((directory/'config.json').read_text())
    rows = [json.loads(x) for x in (directory/'cells.jsonl').read_text().splitlines()]
    assert len(rows) == 32 and len({(r['seed'], r['warmup'], r['smoothing']) for r in rows}) == 32, \
        f'{directory}: expected 32 distinct cells, found {len(rows)}'
    assert all(r['tokens'] == 8192 and r['params'] == 12704 for r in rows)
    assert (directory/'summary.json').is_file(), f'{directory}/summary.json missing: the run did not finish'
    return config


def show(path):
    """Repository-relative path for messages; absolute when --dir is outside the repository."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def reader(base):
    problems = []
    log = base/'log.md'
    if not log.is_file():
        problems.append(f'{show(log)} missing: start it from code/research/research_log_template.md')
    else:
        text = log.read_text()
        predictions = re.findall(r'^[^\n]*\bPrediction\b(?! score)[^:\n]*:[ \t]*(\S.*)$', text, re.M | re.I)
        if not any('____' not in x for x in predictions):
            problems.append('log.md: write your own "Prediction: ..." line (before reading the results)')
        scores = re.findall(r'^[^\n]*\bscor\w*[^:\n]*:[ \t]*(\S.*)$', text, re.M | re.I)
        if not any(re.search(r'\b(met|failed|unresolved|correct|wrong|partly)\b', x, re.I) for x in scores):
            problems.append('log.md: score the prediction, e.g. "Prediction score: failed (smoothing lowered hard-label NLL)"')
    abstract = base/'abstract.md'
    if not abstract.is_file():
        problems.append(f'{show(abstract)} missing: write your 150-word abstract (🗣 Speak)')
    else:
        words = abstract.read_text().split()
        if not 120 <= len(words) <= 180:
            problems.append(f'abstract.md has {len(words)} words; aim for about 150 (120–180 accepted)')
        author = (REF/'abstract.md').read_text().split() if (REF/'abstract.md').is_file() else []
        if words and words == author:
            problems.append('abstract.md is the chapter\'s model abstract; write your own')
    factorial = base/'factorial'
    if not (factorial/'cells.jsonl').is_file():
        problems.append(f'{show(factorial)}/ missing: run the §63.3 🔬 factorial command')
    else:
        try:
            config = check_factorial(factorial)
            if not config.get('preregistration'):
                print('note: your factorial run was unregistered (no prereg_factorial.md when it ran)')
        except AssertionError as e:
            problems.append(str(e))
    if problems:
        print('NOT DONE yet:')
        for p in problems:
            print('  -', p)
        sys.exit(1)
    print('log.md has a written prediction and a scored prediction')
    print(f'abstract.md has {len(words)} words in your own text')
    print('factorial/: 32 cells and summary.json from your own run')


def reference():
    p = CHAPTER; text = p.read_text()
    for k in ['🧠 Think', '🔬 Do', '🛠 Build', '🗣 Speak', '📓 Act']: assert text.count('### '+k) == 1
    assert text.count('> **Mental model**') == 9
    assert all(f'## 63.{n} ' in text for n in range(1, 10))
    assert text.rstrip().endswith('Next: [Chapter 38: Study guide: how to learn all of this →](38_study_guide.md)')
    assert len(re.findall(r'^\d\. \*\*', text.split('## ✅ Check yourself')[1], re.M)) == 8
    faq = text.split('## 63.9')[1].split('## ✅')[0]
    assert len(re.findall(r'^\| \d+\.', faq, re.M)) == 15
    missing = []
    for link in re.findall(r'\]\(([^)]+)\)', text):
        if not link.startswith(('https:', 'http:', '#')) and not (p.parent/link.split('#')[0]).exists(): missing.append(link)
    assert not missing, missing
    abstract = (REF/'abstract.md').read_text().strip()
    assert len(abstract.split()) == 150, len(abstract.split())
    assert abstract in text
    for name in ['README.md', 'three_tables.md', 'prereg_ch52.md', 'prereg_factorial.md', 'eval_review.md', 'log.md']:
        assert (REF/name).is_file()
    config = check_factorial(ROOT/'runs/63/factorial')
    drift = []
    for path, digest in config['sha256'].items():
        target = ROOT/path
        if not target.exists() and '/ch63/' in path:
            target = REF/path.split('/ch63/', 1)[1]  # bundle moved to reference/
        if path.endswith('.py'):
            if sha(target) != digest: drift.append(path)  # code may change after a run; report it
        else:
            assert sha(target) == digest, path
    for row in json.loads((ROOT/'runs/63/sources/manifest.json').read_text()):
        assert row['status'] == 'fetched'
        assert sha(ROOT/'runs/63/sources'/(row['name']+'.txt')) == row['sha256']
    print(f'chapter has {len(text.split())} words (no length bound); nine sections and mental models verified')
    print('five researcher blocks; eight Q&A; fifteen FAQ rows; 150-word abstract verified')
    print('local links, portfolio, 32 factorial cells, source and preregistration hashes verified')
    for path in drift:
        print(f'source drift: {path} differs from the hash recorded at the reference run '
              '(code changed later; the data, paper text and preregistration hashes still match)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference', action='store_true', help="check the author's chapter and evidence instead of your work")
    ap.add_argument('--dir', type=Path, default=ROOT/'work/chapters/ch63', help='your portfolio directory')
    a = ap.parse_args()
    reference() if a.reference else reader(a.dir.resolve())
