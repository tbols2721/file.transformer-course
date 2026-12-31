"""Render measured Chapter 62 receipts and validate the delivered chapter."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from .support import ROOT,sha,write as _write

R=ROOT/'runs/62'
CHAPTER=ROOT/'tutorial/62_project_test_and_eval_suite_for_this_repo.md'

def read(path): return json.loads(Path(path).read_text())
def tail(path,n): return '\n'.join(Path(path).read_text().splitlines()[-n:])
def real(path):
    return float(next(line.split()[1] for line in Path(path).read_text().splitlines() if line.startswith('real ')))

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--fill',action='store_true')
    # Read-only by default: regenerating runs/62/* would overwrite the archived Spark evidence.
    parser.add_argument('--write-evidence',action='store_true',help='rewrite runs/62/REPORT.md and derived JSON (author only)')
    a=parser.parse_args()
    def write(path,obj):
        if a.write_evidence: _write(path,obj)
    cpu=read(R/'ci/pytest.json'); gpu=read(R/'spark/pytest.json')
    c=read(R/'ci/coverage.json');g=read(R/'spark/coverage.json')
    baseline=read(ROOT/'runs/evals/baseline.json')
    gate=read(R/'eval-full-final/gate.json')
    assert cpu['exitstatus']==gpu['exitstatus']==0 and gate['passed']
    replay_cpu=read(R/'replay-cpu.json');replay_gpu=read(R/'replay-gpu.json')
    assert all(row['tokens_equal'] for row in replay_cpu+replay_gpu)
    flakes=read(R/'flakes/report.json');assert len(flakes)==10 and all(x['returncode']==0 for x in flakes)
    manifest=read(ROOT/'code/evals/suite/goldens/manifest.json')
    assert all(row['seconds']<120 for row in manifest['gpt'])
    coverage=[]
    for name in ['TOTAL','code/transformer.py','code/lab_gpt/my_gpt.py','code/lab_gpt/train_gpt.py',
                 'code/data/loader.py','code/nvidia/serve_hf_model.py','code/wmt14/prepare_data.py']:
        def row(obj):
            v=obj['totals'] if name=='TOTAL' else obj['files'][name]['summary']
            return f"{v['covered_lines']}/{v['num_statements']} ({v['percent_covered']:.2f}%)"
        coverage.append(f'| `{name}` | {row(c)} | {row(g)} |')
    metrics=read(R/'eval-full-final/translation/report.json')['corpus']
    evaltable=[]
    for name,v in baseline['tasks'].items():
        meaning='mean normalized sentence chrF' if name=='translation' else 'binary task score; fixed bank'
        evaltable.append(f"| {name} | {v['n']} | {v['mean']:.6f} | {meaning} |")
    metricstable=[f"| {name} | {v['score']:.6f} | [{v['low']:.6f}, {v['high']:.6f}] | held-out prefix, smoke checkpoint |" for name,v in metrics.items()]
    markers='\n'.join(f'| `{k}` | {v} |' for k,v in gpu['marker_counts'].items() if k!='xfail')
    gpu_lines=[line for line in (R/'gpu-verify.log').read_text().splitlines() if 'device=cuda initial=' in line]
    eval_lines=[line for line in (R/'eval-full-final.log').read_text().splitlines() if line.startswith('{') or line.startswith('suite seconds') or line.startswith('recorded baseline')]
    cpu_lines=(R/'cpu-suite-final.log').read_text().splitlines()
    index=next(i for i,x in enumerate(cpu_lines) if 'passed,' in x and 'xfailed' in x)
    replacements={
        'CPU_TAIL':'\n'.join(cpu_lines[index-5:index+1]),'BUILD':(R/'build-goldens.log').read_text().strip(),
        'CPU_ERRORS':', '.join(str(x['max_abs']) for x in replay_cpu),
        'GPU_ERRORS':', '.join(str(x['max_abs']) for x in replay_gpu),'GPU_TOKENS':'all match',
        'TRAIN_CPU':(R/'training-cpu.log').read_text().strip(),'TRAIN_GPU':'\n'.join(gpu_lines),
        'WMT':(R/'wmt-audit.log').read_text().strip(),'ENDPOINT':tail(R/'endpoint.log',1),
        'EVAL_TAIL':'\n'.join(eval_lines),'EVAL_TABLE':'\n'.join(evaltable),
        'TRANSLATION_TABLE':'\n'.join(metricstable),'NUMBERS':(R/'numbers.json').read_text().strip(),
        'SMOKE':'\n'.join(cpu_lines[index+2:]),'SPARK_TAIL':tail(R/'spark-suite.log',6),
        'MARKERS':markers,'COVERAGE':'\n'.join(coverage),'FLAKES':(R/'flakes.log').read_text().strip(),
        'GATE_TESTS':(R/'gate-tests.log').read_text().strip()}
    if a.fill and a.write_evidence:
        text=CHAPTER.read_text()
        for key,value in replacements.items(): text=text.replace('{{'+key+'}}',value)
        text=text.replace('23_reproducing_translation.md','23_reproducing_the_paper.md')
        CHAPTER.write_text(text)
    environment=dict(host=platform.node(),machine=platform.machine(),python=sys.version,git='unavailable: checkout has no .git',
        timestamp=datetime.now(timezone.utc).isoformat(),packages={n:importlib.metadata.version(n) for n in
        ['torch','numpy','pytest','pytest-cov','hypothesis','transformers','sacrebleu','sentencepiece']})
    write(R/'environment.json',environment)
    # Actual recorded elapsed times; timeout ceilings for early jobs without timers.
    measured={name:real(R/file) for name,file in [
        ('cached scorer-registration repair','eval-full-time.txt'),
        ('final GPU diagnostics and prior complete suite','gpu-verify-final-time.txt'),
        ('corrected fresh full model bank','eval-full-final-time.txt'),
        ('full-bank cached gate','eval-gate-time.txt'),
        ('final complete suite wrapper including any queue wait','spark-suite-final-time.txt')]}
    ceilings={'checkpoint builder':480,'first eval scorer-registration failure':480,
        'first GPU verification with bad replay helper':480,
        'full eval before translation weight-load fix':480,'weight-tie diagnostic':60}
    budget=dict(recorded_elapsed_seconds=measured,unmeasured_job_timeout_ceilings_seconds=ceilings,
        conservative_total_gpu_reservation_upper_minutes=(sum(measured.values())+sum(ceilings.values()))/60,
        exact_total='unverified: early whole-job timers absent; queue time excluded by ceilings or conservatively included in final wrapper wall time')
    assert budget['conservative_total_gpu_reservation_upper_minutes']<=40
    write(R/'gpu-budget.json',budget)
    suites=[]
    for label,obj in [('Spark CPU',cpu),('Spark complete',gpu)]:
        outcome=Counter(x['outcome'] for x in obj['reports'] if x['phase']=='call')
        suites.append(f"| {label} | {obj['seconds']:.3f} | {dict(outcome)} |")
    marker_times={}
    for label,obj in [('Spark CPU',cpu),('Spark complete',gpu)]:
        files=defaultdict(float)
        for row in obj['reports']: files[row['nodeid'].split('::')[0]]+=row['seconds']
        marker_times[label]=dict(files)
    write(R/'suite-runtimes.json',marker_times)
    files=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'code/evals/suite').rglob('*') if p.is_file() and '__pycache__' not in str(p))
    hashes={p:sha(ROOT/p) for p in files}
    for p in ['code/transformer.py','code/lab_gpt/my_gpt.py','code/lab_gpt/train_gpt.py',
              'code/wmt14/train_translation.py','code/data/loader.py','code/nvidia/serve_hf_model.py',
              'code/evals/harness.py','code/evals/scorers.py','code/16_post_training.py']:
        hashes[p]=sha(ROOT/p)
    write(R/'source-manifest.json',hashes)
    sources=read(ROOT/'code/evals/suite/sources.json');write(R/'sources.json',sources)
    report=f'''# Chapter 62 execution and integration report

Host: `{environment['host']}` / `{environment['machine']}`; terminal CLI on Linux. CPU means Spark CPU. Torch `{environment['packages']['torch']}`. No Git metadata; no commit created. Chapter word count: {len(CHAPTER.read_text().split())}.

## Delivered and run

- Chapter: `tutorial/62_project_test_and_eval_suite_for_this_repo.md`.
- Executable suite, small trained golden artifacts, markers, Make targets, CI integration copy: `code/evals/suite/`.
- Model baseline: `runs/evals/baseline.json`; full fresh-generation log: `runs/62/eval-full-final.log`.
- Full-bank gate replay: `runs/62/eval-gate.log`, `runs/62/eval-full-final/gate.json`. Cache hits are replay, not fresh inference.
- Complete file hashes: `runs/62/source-manifest.json`; versions: `runs/62/environment.json`.
- CPU/GPU model diagnostics: `training-cpu.json`, `training-gpu.json`; trained checkpoint build: `build-goldens.log` and `build/`.
- Every displayed output is from a named `runs/62/` log or derived JSON. This chapter uses 62 paths; generic Ch58 path instructions in the shared brief are superseded by the explicit Chapter 62 report/file assignment.

## Results

| Run | Pytest session seconds | Call-phase outcomes (xfail appears as skipped here) |
|---|---:|---|
{chr(10).join(suites)}

CPU summary: `{cpu_lines[index]}`. Spark summary: `{tail(R/'spark-suite.log',1)}`.

In these archived runs, one strict expected failure documented the GPT sampler's omitted final legal start. `known-window-red.log` preserves the actual failing assertion, rerun with `--runxfail`. The subsequent sampler v2 fix removed that obsolete marker; fresh validation and checkpoint compatibility policy are in `runs/sampler_v2_20261009/REPORT.md`. The historical counts above remain unchanged.

### Counts per marker (overlap; not additive)

| Marker | Collected |
|---|---:|
{markers}

Per-file runtime for both measured surfaces is in `suite-runtimes.json`; laptop runtime is **(unverified)** for every suite. Both measured devices belong to the Spark.

### Coverage as executed, parent-process instrumentation

| File | Spark CPU | Spark complete |
|---|---:|---:|
{chr(10).join(coverage)}

`--cov=code` includes unrelated modules and some test files. CLI subprocesses run but are not comprehensively included in parent coverage. This is statement coverage, not branch coverage or assertion strength.

### Fixed-bank model observations

| Task | N | Score | Meaning |
|---|---:|---:|---|
{chr(10).join(evaltable)}

| Corpus metric | Score | Percentile interval | Meaning |
|---|---:|---|---|
{chr(10).join(metricstable)}

Refusal is a category-level phrase proxy and includes benign controls, not a robust safety certification. Long context uses repetitive filler, not a general reasoning benchmark. Translation is a newly trained 30-step WMT14-prefix smoke model; no pre-existing usable translation checkpoint was present. Full corpus scores and metric signatures are in `eval-full-final/translation/report.json`.

### Tolerances and flakes

Spark CPU exact replay: {[r['max_abs'] for r in replay_cpu]}; Spark CUDA max-absolute logit differences: {[r['max_abs'] for r in replay_gpu]}; all greedy IDs match. Laptop tolerances **(unverified)**. CPU golden tests use atol=2e-6, rtol=1e-5; CUDA absolute-error guard is 3e-5, a conservative policy above observed errors, not a measured two-machine bound.

Ten fresh subprocess trials of the 12 selected property/training tests passed. All individual logs and durations are under `flakes/`; selection stayed the same while unrelated cases were added during authoring, so deselected counts vary. These trials do not measure robustness under new seeds or different hardware. One-sided ten-zero-failure bound under independent Bernoulli trials: see `numbers.json`.

## GPU time budget

Exact cumulative whole-job GPU reservation time is **(unverified)** because the early jobs lacked enclosing wall timers. Every GPU command had the shared lock and a timeout of at most 480 seconds; the diagnostic had 60 seconds. Recorded subprocess checkpoint durations are below 120 seconds each. Conservative cumulative reservation upper bound, using timeout ceilings for untimed jobs and actual recorded elapsed times for timed jobs: **{budget['conservative_total_gpu_reservation_upper_minutes']:.3f} minutes**, below the 40-minute limit. This bound is not claimed as measured GPU utilization time.

Timed jobs, seconds: `{measured}`.
Untimed jobs and ceiling seconds: `{ceilings}`.
Exact inputs and calculation: `gpu-budget.json`. Queue waiting occurred behind another user's lock and is not interpreted as model execution. The final wrapper timer conservatively includes any queue wait.

## Preserved failures and findings

- Restricted executor initially could not see the GPU driver; host executor could. No driver or system configuration change.
- Snap uv failed in the restricted executor; authorized host install added Hypothesis, pytest-cov, coverage, sortedcontainers into `.venv` only. `dependencies*.log` records both attempts.
- Scorer registered into a second imported dictionary: `eval-full-first-failure.log`; fixed registration targets `harness.SCORERS`; adapter test added.
- Measurement helper omitted checkpoint load: `replay-*-before-fix.json`, `gpu-verify-before-fix.log`; fixed and guarded.
- Translation adapter omitted checkpoint load: `eval-unloaded-translation/`, its log, and `baseline-before-translation-fix.json` are INVALID model measurements, preserved for audit. Earlier `eval-full/` translation outputs share that defect. Only `eval-full-final/` is accepted.
- WMT14 raw paired-text audit: {read(R/'wmt-audit.json')}.
- No corpus or production model/trainer source was changed.

## CI integration and remaining unverified items

The tested command is `make -f code/evals/suite/Makefile test eval-smoke`. Root Makefile and `.github/workflows/` are outside this chapter's edit scope. Merge/include the supplied targets into the root Makefile; install `code/evals/suite/ci.yml` as a repository workflow; reconcile marker configuration. The workflow itself was not executed remotely, and a clean GitHub dependency installation is **(unverified)**. Chapter 61's original files were preserved. `integration.patch` is a ready root integration diff; `git apply --check` returned zero in `integration-check.log`.

Laptop commands **[expected; unverified]** from its matching checkout:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code make -f code/evals/suite/Makefile test eval-smoke OUT=runs/62/laptop
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code .venv/bin/python -m evals.suite.measure replay --out runs/62/laptop/replay.json
```

No laptop endpoint was supplied or contacted. No optional Chapter 56 large-server deployment, no Chapter 57 run (chapter absent), no multi-rank NCCL or remote rendezvous was performed. Git commit **(unverified/unavailable)** because `.git` is absent. No weights downloaded, no cloud resources, no Docker containers, no sudo/apt, no external messages.

## Verification commands and evidence

The chapter quotes the tested CPU Make command, checkpoint build, diagnostics, WMT audit, full model bank, complete Spark wrapper, arithmetic and gate-test commands beside their actual output. `build/` retains each trainer's stdout. `cpu-suite-final.log`, `spark-suite.log`, `eval-gate.log`, `gate-tests.log`, `metric-example.json`, and `flakes.log` supply the final checks. GPU job wrapper: `gpu_verify.py`; bounded entry point: `spark_job.sh`.

## Suggested cross-links (not edits to other chapters)

- Chapter 19 training/resume: “Run the repository contracts in Chapter 62 §§62.4–62.5.”
- Chapter 23 preparation and translation: “Audit data and a translation eval in Chapter 62 §§62.6–62.9.”
- Chapter 39 loader: “Enumerate legal windows with Chapter 62 §62.6.”
- Chapter 42 evaluation: “Build the repository suite in Chapter 62.”
- Chapters 58–61: “Use these components together in Chapter 62.”
- `code/README.md`: add scoped Make entry points after integration.

## Sources [from docs], fetched 2026-10-06

'''
    report+='\n'.join(f"- [{s['name']}]({s['url']}): {s['scope']}." for s in sources)
    report+='\n\n## Files\n\n'+'\n'.join('- `'+p+'`' for p in files)
    report+='\n\nCH62 DONE\n'
    if a.write_evidence:
        (R/'REPORT.md').write_text(report)
        (ROOT/'runs/evals/REPORT.md').write_text(report)
    chapter=CHAPTER.read_text()
    assert '{{' not in chapter, 'unfilled measured-output placeholder'
    # No word-count bound: AUTHORING.md removed length quotas on 2026-10-09.
    assert chapter.rstrip().endswith('Next: [Chapter 63: Evaluating research claims — audits, ablations, statistics, pre-registration, leaderboard forensics →](63_evaluating_research_claims.md)')
    headings=['🧠 Think: the question behind this chapter','🔬 Do: an experiment, end to end',
        '🛠 Build: the artefact','🗣 Speak: explain it out loud',"📓 Act: the researcher's log"]
    assert all(h in chapter for h in headings)
    for target in re.findall(r'\]\(([^)]+)\)',chapter):
        if target.startswith(('http:','https:')): continue
        path=target.split('#')[0]
        assert (CHAPTER.parent/path).exists(),target
    print(f'chapter words={len(chapter.split())}; researcher blocks=5; local links=PASS; placeholders=0')
    print('CPU:',cpu_lines[index]);print('Spark:',tail(R/'spark-suite.log',1))
    print(f'full gate=PASS; flake trials=10/10; GPU reservation upper bound={budget["conservative_total_gpu_reservation_upper_minutes"]:.3f} minutes')

if __name__=='__main__': main()
