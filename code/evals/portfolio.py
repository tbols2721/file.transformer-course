"""Create your bounded Chapter 58 portfolio (🛠 Build); no weights and no neighboring code.

Writes to --out (default work/chapters/ch58). Copies the code, task files and the saved
evidence JSONs from --runs (default: the author's runs/58) into <out>/snapshot/, records
your own 🔬 result <out>/format_diagnostic.json (run eval_diagnostics.py first), and hashes
everything into <out>/manifest.json. It never overwrites an existing eval_card.md,
README.md or log.md: those become yours once written. The author's finished bundle is
runs/research/reference/ch58/. Check the result with code/evals/check_ch58.py.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from harness import ROOT,atomic_json,io_args,parse_io

CODE=['code/evals/harness.py','code/evals/scorers.py','code/evals/build_items.py',
      'code/evals/schema.md','code/evals/eval_card_template.md','code/evals/test_ch58.py',
      'code/evals/tasks/arithmetic.jsonl','code/evals/tasks/instructions.jsonl','code/evals/tasks/papers.jsonl',
      'code/evals/tasks/registry.json']
EVIDENCE=['statistics.json','lm_reconciliation.json','batch_probe.json']

CARD=('# Local Evals v1.0 (starter card: edit it to describe your run)\n\n'
      'Starter written by code/evals/portfolio.py from the reference runs in runs/58; replace any value you did not reproduce.\n\n'
      'Constructs: strict arithmetic plus final-line compliance; checkable surface instruction constraints; supplied-explainer QA.\n'
      'Counts: 200 / 60 / 40. Groups: expressions / six templates / ten source documents.\n'
      'Source: code/evals/tasks, generated seed 58; SHA-256 hashes in registry and manifest.\n'
      'Models: Qwen2.5-0.5B-Instruct and Qwen3-0.6B, offline immutable cached snapshots, CUDA bf16, greedy.\n'
      'Arithmetic budget 96 new tokens; other tasks 48. Item bootstrap 10000 draws seed 0; group means also recorded.\n'
      'All main runner failures: zero. Truncation retained. Cache responses, rerun scorers.\n'
      'Label review: chapter-author draft; independent human verification pending.\n'
      'Leakage: no local eight-word or cosine>=0.8 flags against the named Chapter 36 training corpus. Qwen pretraining unavailable.\n'
      'Strict arithmetic scores: 0.60 and 0.365. Post-hoc bold removal: 0.60 and 0.92; do not merge these protocols.\n'
      'lm-eval: 0.62; matching its batch ordering reproduces all generated texts.\n'
      'No claim about general reasoning superiority, production reliability, benchmark leadership, or absence of Qwen contamination.\n'
      'Next version: independently reviewed items and predeclared Markdown policy, evaluated on fresh holdout.\n')
README=('# Chapter 58 portfolio\n\nThree authored evals, local harness, scorer tests, statistics, and controlled parser/batch diagnostics.\n\n'
        'The snapshot mirrors relative repository paths for inspection; execute scripts from the repository root using its code/eval dependencies.\n'
        'My 🔬 result: format_diagnostic.json. Reference results: runs/58 and runs/research/reference/ch58. Human item verification and critique: pending.\n')
LOG=('# Research log, Chapter 58\n\nDate:\nQuestion: How sensitive is apparent arithmetic performance to the scorer and batching?\n'
     'Prediction: [write before running eval_diagnostics.py: which model does bold removal change more, and by how much?]\n'
     'Result:\nSurprise:\nPrediction score: [met / failed / partly met, with the criterion]\nNext:\n'
     'Critique and response: [pending; use code/research/critique_prompt.md]\n')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path): return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__),runs=True))
    dest=a.out; dest.mkdir(parents=True,exist_ok=True); records=[]
    mine=dest/'format_diagnostic.json'
    if not mine.exists():
        raise SystemExit(f'{mine} not found: run the 🔬 diagnostic first: .venv/bin/python code/evals/eval_diagnostics.py --out {dest}')
    sources=[(ROOT/n,n) for n in CODE]+[(a.runs/n,rel(a.runs/n)) for n in EVIDENCE]
    for source,name in sources:
        target=dest/'snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(source,target)
        digest=sha(source)
        assert digest==sha(target)
        records.append({'source':name,'copy':rel(target),'sha256':digest})
    records.append({'source':'reader 🔬 result','copy':rel(mine),'sha256':sha(mine)})
    atomic_json(dest/'manifest.json',records)
    kept=[]
    for name,text in [('README.md',README),('eval_card.md',CARD),('log.md',LOG)]:
        if (dest/name).exists(): kept.append(name)   # refuse to overwrite the reader's own text
        else: (dest/name).write_text(text)
    print(json.dumps({'copied_files':len(records)-1,'hashes_match':True,'kept_existing':kept,
                      'portfolio':rel(dest)},sort_keys=True))
if __name__=='__main__': main()
