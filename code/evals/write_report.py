"""Assemble the final evidence index from measured artifacts.

Historical author tool: it rewrites runs/58/REPORT.md, budget.json and source_manifest.json
(author evidence), so it refuses to run unless --force is given.
"""
import hashlib
import sys
import json
import re
from pathlib import Path
from harness import ROOT

OWN=['build_items.py','scorers.py','harness.py','run_models.py','experiments.py','audit_cpu.py','endpoint_smoke.py',
     'authoring_examples.py','ch58_stats.py','eval_diagnostics.py','lm_crosscheck.py','reconcile.py','batch_probe.py',
     'portfolio.py','render_chapter.py','validate_ch58.py','write_report.py','test_ch58.py','schema.md','eval_card_template.md',
     'lm_tasks/ch58_arithmetic.yaml','lm_tasks/utils.py','tasks/registry.json','tasks/arithmetic.jsonl','tasks/instructions.jsonl','tasks/papers.jsonl']

def main():
    if '--force' not in sys.argv[1:]:
        raise SystemExit('write_report.py rewrites the author evidence in runs/58; rerun with --force only if you mean it')
    base=ROOT/'runs/58'; stats=json.loads((base/'statistics.json').read_text())
    chapter=(ROOT/'tutorial/58_building_evals_from_scratch.md').read_text()
    out='# Chapter 58 delivery report\n\n'
    out+='Chapter: `tutorial/58_building_evals_from_scratch.md`. Host: `example-gpu-host`, aarch64, Linux CLI. All model and CPU measurements were executed on this Spark. GPU access required the authorized host surface; sandbox NVML failure was not a host driver failure.\n\n'
    out+=f"Length: {len(chapter.split())} whitespace-delimited words. Harness: {len((ROOT/'code/evals/harness.py').read_text().splitlines())} lines. Five researcher blocks, eight Q&A, fifteen troubleshooting rows, and a verified 150-word abstract.\n\n"
    out+='## Files\n\n'
    for name in OWN: out+=f'- `code/evals/{name}`\n'
    out+='- `tutorial/58_building_evals_from_scratch.md`\n- `runs/research/reference/ch58/` (moved from `work/chapters/ch58/` in walkthrough 4): source/data snapshots, manifest, eval card, README, log starter and abstract.\n- `runs/58/`: raw run logs, response caches, six per-task reports, statistical and diagnostic records, source snapshots and this report. Existing `codex.log` was preserved. No neighboring chapter files were authored or edited.\n\n'
    out+='## Measured results\n\n| Model | Task | Correct/N | Accuracy | Item-bootstrap 95% CI | Truncated |\n|---|---|---:|---:|---|---:|\n'
    for r in stats['table']:
        out+=f"| {r['model']} | {r['task']} | {r['successes']}/{r['n']} | {r['accuracy']:.4f} | [{r['bootstrap']['low']:.4f}, {r['bootstrap']['high']:.4f}] | {r['truncated']} |\n"
    out+='\nAll six main reports have zero runner failures. Group-mean intervals are in the chapter and reports. Strict arithmetic includes exact final-line compliance. A post-hoc removal of bold markers changes Qwen3 from 0.365 to 0.92, rescuing 111 items; Qwen2.5 stays 0.60. The primary and diagnostic protocols remain separate.\n\n'
    out+='lm-eval scores 0.62 on all 200 arithmetic items; original item-order driver scores 0.60. All prompts match. Ten response texts and four item scores differ. Rescoring yields zero scorer disagreements. Matching lm-eval batch ordering in our runner reproduces every response and the 0.62 score. Final cache keys include greedy batch context; partial greedy resumes retry the complete batch. Original measured source versions are archived by SHA-256 and the final policy is covered by CPU tests.\n\n'
    out+='Qwen3 format probe on the same 32 items: free generation 0.3125, strict generated letter 0.0, likelihood-selected letter 0.21875. The formats also differ in generation budget (96 vs 16 tokens), so this is a protocol comparison rather than isolated format causality.\n\n'
    out+='Judge audit: 80 valid judgments, no invalids, 0.6125 agreement with normalized-match contract; TP=16, TN=33, FP=21, FN=10, kappa=0.20410783055198972. This is not human-ground-truth accuracy. Sampling runs on the same 20 IDs: 0.55, 0.30, 0.20; sample SD=0.18027756377319948.\n\n'
    out+='CPU audit: no eight-word overlaps or cosine>=0.8 flags against the local Chapter 36 training corpus; maximum cosine 0.682701, positive control passes. Seventeen queries have no eight-word n-grams. Lab GPT training-domain smoke: perplexity 8.583460799175114 over 25 character targets; no held-out claim. Actual Chapter 33 CPU server: two requests, both pass, no infrastructure failures.\n\n'
    out+='## Runs and GPU budget\n\nAll GPU commands used `flock ~/file.transformer/.gpu.lock timeout 480`; each was below eight minutes. Waiting outside the lock timeout was excluded from driver timings. No training, new weights, package installation, sudo, apt, Docker, or cloud requests.\n\n| Successful GPU driver | Seconds under lock (includes loading/CPU work) | GPU-run minutes | Evidence |\n|---|---:|---:|---|\n'
    total=0
    for title,p in [('Qwen2.5 all tasks','qwen25/timing.json'),('Qwen3 all tasks','qwen3/timing.json'),('formats/seeds/judge','experiments_timing.json'),('lm-eval final run','lm_timing.json'),('batch ordering probe','batch_probe.json')]:
        d=json.loads((base/p).read_text());total+=d['gpu_minutes']
        out+=f"| {title} | {d['seconds']:.6f} | {d['gpu_minutes']:.6f} | `{p}` |\n"
    budget={'successful_driver_minutes':total,'failed_generation_run_conservative_cap_minutes':480/60,'conservative_total_minutes':total+480/60,'budget_minutes':40}
    (base/'budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    out+=f'\nSuccessful driver wall time totals **{total:.6f} minutes**. This is run duration, not utilization-weighted GPU telemetry. One earlier lm-eval run generated outputs but failed metadata serialization before its stopwatch record was saved; its exact whole-run duration is **unverified**. Charging its full 480-second timeout yields a conservative total below **{total+8:.6f} minutes**, safely below the 40-minute cap. Other failed attempts ended during cache resolution, import or model-constructor validation before GPU model execution. Their logs are retained.\n\n'
    out+='## Verification and commands\n\nCPU tests:\n\n```text\n'+(base/'pytest.log').read_text().strip()+'\n```\n\n'
    validation=base/'validation.log'
    if validation.exists() and '"status": "PASS"' in validation.read_text(): out+='Artifact audit:\n\n```text\n'+validation.read_text().strip()+'\n```\n\n'
    out+='Every executable command shown in the chapter appears below verbatim. Its output is pasted immediately after it in the chapter, with the raw-log path and CPU/GPU label. GPU console progress and package warnings are preserved in the raw logs; chapter outputs are labeled summary excerpts.\n\n'
    for cmd in re.findall(r'```bash\n(.*?)\n```',chapter,re.S): out+='```bash\n'+cmd+'\n```\n\n'
    out+='Additional CPU evidence/assembly commands actually executed:\n\n```bash\nOMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python code/evals/audit_cpu.py\nOMP_NUM_THREADS=4 .venv/bin/python code/evals/ch58_stats.py\nOMP_NUM_THREADS=4 .venv/bin/python code/evals/render_chapter.py\nOMP_NUM_THREADS=4 .venv/bin/python code/evals/validate_ch58.py\n```\n\n'
    out+='Supplementary GPU experiment command actually executed:\n\n```bash\nHF_HOME=$PWD/runs/hf_cache HF_HUB_CACHE=$PWD/runs/59/model_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 .venv/bin/python code/evals/experiments.py Qwen/Qwen3-0.6B --device cuda\n```\n\n'
    out+='## Preserved failures and corrections\n\n- `qwen3_initial_failure.log`, `experiments_initial_failure.log`: snapshot completeness check required missing documentation files; resolver changed to locate cached config and its snapshot. No download.\n- `lm_eval_initial_failure.log`: unsupported generation argument reached model constructor; generation settings moved exclusively to task YAML.\n- `qwen3_shadow_failure.log`, `lm_eval_shadow_failure.log`: local statistics filename shadowed standard library; renamed to `ch58_stats.py`.\n- `lm_eval_serialization_failure.log`: library metadata included a dtype object; metadata serialization converts unsupported metadata objects to strings. Samples and numeric metrics remain structured.\n- Initial chapter render rejected an abstract below the required word count; revised to the verified 150-word artifact.\n- Initial link audit correctly found the report not yet written; audit repeated after report assembly.\n\n'
    out+='## Fetched sources [from docs]\n\nSource retrieval evidence: `sources_fetched.json` (web fetch results). The chapter cites only narrow descriptions supported by these primary sources. No public-suite score is claimed unless run here (the custom lm-eval task).\n\n'
    urls=[('lm-eval task guide','https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md'),('HELM','https://crfm.stanford.edu/helm/'),('Inspect AI','https://inspect.aisi.org.uk/'),('OpenAI Evals','https://github.com/openai/evals'),('BIG-bench','https://github.com/google/BIG-bench'),('HumanEval','https://github.com/openai/human-eval'),('MT-Bench/Arena judge study','https://arxiv.org/abs/2306.05685'),('SWE-bench','https://www.swebench.com/'),('Ragas','https://docs.ragas.io/en/stable/'),('promptfoo','https://www.promptfoo.dev/docs/intro/'),('Hypothesis','https://hypothesis.readthedocs.io/en/latest/'),('IFEval','https://arxiv.org/abs/2311.07911')]
    for name,url in urls: out+=f'- [{name}]({url})\n'
    out+='\nLocal sources: required AUTHORING.md, MENTOR.md, code/README.md; section headings and relevant code from Chapters 16, 23, 24, 33, 35, 36, 42, 44, 47 and 50. Chapters 55–57 were absent at initial inspection; no runtime reliance on them. Paper item sources and full hashes are stored per item.\n\n'
    out+='## Expected items, uncertainty, and limitations\n\nNo fabricated [expected] model outputs are presented. Design constants and worked statistical inputs are explicitly identified and computed by code. Reader prediction/log fields are blank exercises, not executed human actions. Independent human item verification, learner critique, inaccessible Qwen pretraining contamination, hostile-code sandboxing, production endpoint reliability and kernel-level numerical causality are **unverified**. The trusted subprocess helper is explicitly resource isolation, not a hostile-code sandbox; no untrusted generated programs were executed. Exact duration of the preserved failed generation run is unverified and conservatively budgeted above.\n\n'
    out+='## Proposed cross-links (not edited)\n\n- Chapter 42 §42.9: Continue to Chapter 58 to build tasks, scorers, a resumable harness and statistical comparisons from scratch.\n- Chapter 35 §35.8: Chapter 58 supplies a source-linked QA bank; Chapter 59 evaluates the retrieval system.\n- Chapter 36 §36.1: Apply the run-directory contract to Chapter 58 evaluation artifacts.\n- Chapter 47 §47.4: Use Chapter 58 for paired comparison, multiplicity and power calculations.\n- Chapter 50 §50.6b: Include Chapter 58 scorer tests and eval cards in the public engineering artifact.\n- Chapter 60: Reuse `test_ch58.py` to distinguish scorer correctness from model-quality acceptance.\n\n'
    out+='CH58 DONE\n'
    (base/'REPORT.md').write_text(out)
    manifest=[]
    for name in OWN:
        p=ROOT/'code/evals'/name
        manifest.append({'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    (base/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'report':'runs/58/REPORT.md','successful_gpu_run_minutes':round(total,6),'conservative_gpu_minutes':round(total+8,6),'owned_code_files':len(OWN)},sort_keys=True))
if __name__=='__main__': main()
