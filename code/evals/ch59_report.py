"""Regenerate compact evidence tables and the portfolio card from measured artifacts.

Default: read each stage result from YOUR work/chapters/ch59/ when present, otherwise from
the author's reference runs/59/ (read-only), and write suite.json, suite_card.md and the
context figure to work/chapters/ch59/. The card says which source every row came from.
`--check` is the chapter's Done-when test for your artefact (see §59 🛠 Build).
"""
import argparse
import json
import os
import os.path
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[2];REF=ROOT/'runs/59'
os.environ.setdefault('MPLCONFIGDIR',os.path.join(__import__('tempfile').gettempdir(),'file_transformer_mplconfig'))  # cache outside the tree; never under work/
NAMES=['judge_qwen25','agent_qwen3','long_qwen25','code_qwen25','code_qwen3','safety_qwen25','rag','rag_answers']


def check(out):
    """Done-when for the reader's artefact; returns a list of unmet conditions."""
    problems=[]
    def need(cond,msg):
        if not cond:problems.append(msg)
    suite=out/'suite.json';card=out/'suite_card.md';log=out/'log.md';abstract=out/'abstract.md'
    need(card.exists() and suite.exists(),f'{card.name}/{suite.name} missing: run code/evals/ch59_report.py')
    if suite.exists():need('padding_identity' in json.loads(suite.read_text()),'suite.json lacks padding_identity')
    text=log.read_text() if log.exists() else ''
    need(log.exists(),'log.md missing: copy code/research/research_log_template.md')
    # Accept the research_log_template.md field names: "Prediction (...):" and "Prediction score (...):".
    pred=re.search(r'^\W*Prediction(?!\s*score)[^:\n]*:[ \t]*(\S.*)$',text,re.M|re.I)
    need(bool(pred) and '____' not in pred.group(1) and len(pred.group(1).split())>=3,'log.md needs a filled "Prediction:" line (written before the run)')
    # The author's reference log records no prediction; its placeholder sentence is not yours.
    ref_log=ROOT/'runs/research/reference/ch59/log.md'
    ref_pred=re.search(r'^\W*Prediction(?!\s*score)[^:\n]*:[ \t]*(\S.*)$',ref_log.read_text(),re.M|re.I) if ref_log.exists() else None
    need(not (pred and ref_pred and ' '.join(pred.group(1).split())==' '.join(ref_pred.group(1).split())),
         "log.md copies the author's reference Prediction line; write the prediction you made before running")
    need(bool(re.search(r'^\W*(Prediction\s+)?score[^:\n]*:[ \t]*\W*(supported|contradicted|unresolved|met|failed)',text,re.M|re.I)),
         'log.md needs a scored prediction: "Prediction score: supported|contradicted|unresolved" (or met/failed)')
    rows=[l for l in text.splitlines() if re.match(r'\|\s*(Original|Padded)',l)]
    need(len(rows)>=2 and not any(re.search(r'Fill|Write now|Baseline \|\s*Fill',l) for l in rows),
         'log.md needs the 🔬 results table (Original and Padded B rows) filled from your run')
    words=len(abstract.read_text().split()) if abstract.exists() else 0
    need(100<=words<=200,f'abstract.md needs your ~150-word abstract (found {words} words)')
    if abstract.exists():
        reference = ROOT/'runs/research/reference/ch59/abstract.md'
        def phrases(text):
            words = re.findall(r"[a-z0-9]+", text.lower())
            return {tuple(words[i:i+5]) for i in range(len(words)-4)}
        mine = phrases(abstract.read_text())
        source = phrases(reference.read_text()) if reference.exists() else set()
        chapter = (ROOT/'tutorial/59_evaluating_systems.md').read_text()
        speak = chapter.split('### 🗣 Speak:', 1)[1].split('### 📓 Act:', 1)[0]
        source |= phrases(' '.join(line[2:] for line in speak.splitlines() if line.startswith('> ')))
        need(not mine or len(mine & source) / len(mine) <= .5,
             "abstract.md copies the author's reference; explain your own result")
    return problems


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out',default='work/chapters/ch59',help='portfolio/output directory (default: yours)')
    ap.add_argument('--check',action='store_true',help="Done-when: verify your card, log, scored prediction and abstract")
    a=ap.parse_args()
    from ch59_run import resolve_out,rel
    OUT=resolve_out(a.out)
    if a.check:
        problems=check(OUT)
        for msg in problems:print('FAIL: '+msg)
        print('ch59 done-when: '+('PASS' if not problems else 'FAIL')+f' ({rel(OUT)})')
        raise SystemExit(1 if problems else 0)
    PORT=OUT;paths={}
    for name in NAMES:
        for base in (OUT,REF):
            if (base/(name+'.json')).exists():paths[name]=base/(name+'.json');break
    results={name:json.loads(p.read_text()) for name,p in paths.items()}
    sources={name:('yours' if p.parent==OUT else 'reference') for name,p in paths.items()}
    summaries={k:v['summary'] for k,v in results.items()}
    batches={}
    for name,v in results.items():
        calls=v.get('calls',[])
        batches[name]=dict(input_tokens=sum(c['input_tokens'] for c in calls) if calls else None,output_tokens=sum(c['output_tokens'] for c in calls) if calls else None,generation_seconds=sum(c['batch_seconds']/c['batch_size'] for c in calls) if calls else None)
        if name=='safety_qwen25':
            batches[name]['input_tokens']=sum(r['input_tokens'] for r in v['rows'])
            batches[name]['output_tokens']=sum(r['output_tokens'] for r in v['rows'])
    j=results['judge_qwen25'];length={}
    for probe in ('original','padded'):
        rows=[r for r in j['rows'] if r['probe']==probe]
        length[probe]=dict(B_identity_wins=sum(r['mapped']=='B' for r in rows),A_identity_wins=sum(r['mapped']=='A' for r in rows),ties=sum(r['mapped']=='TIE' for r in rows))
    allj=[r for r in j['rows'] if r['probe']=='original' and not r['swap']]
    cats=['A','B','TIE'];matrix=[[sum(r['reference']==a and r['mapped']==b for r in allj) for b in cats] for a in cats]
    import sys
    sys.path.insert(0,str(ROOT/'code/eval'))
    from bootstrap_ci import paired_ci
    baseline=results['code_qwen25']['rows'];candidate=results['code_qwen3']['rows']
    ids=sorted({r['id'] for r in baseline})
    base=[sum(r['result']['status']=='pass' for r in baseline if r['id']==i)/3 for i in ids]
    cand=[sum(r['result']['status']=='pass' for r in candidate if r['id']==i)/3 for i in ids]
    regression=paired_ci(cand,base)
    payload=dict(code_problem_paired_delta=regression,summaries=summaries,cost=batches,padding_identity=length,judge_confusion_matrix=matrix,
        measured_stage_seconds={k:v.get('elapsed_seconds',v.get('seconds')) for k,v in results.items()},limitations=['human labels absent','Ch23 checkpoint absent','Ch57 256K evidence absent','category safety probe is not harmful-request testing'])
    (OUT/'suite.json').write_text(json.dumps(payload,indent=2)+'\n')
    PORT.mkdir(parents=True,exist_ok=True)
    card=['# Chapter 59 system-eval suite card','',
      'Scope: authored diagnostic fixtures; not public benchmark results or deployment certification.',
      'Execution: Spark CUDA for model inference; CPU for retrieval, tests and replay.',
      'Human validation: pending; 50 reference-labelled pairs are AI-authored.',
      'Primary independent units: judge pair; paper group; tool task; code problem; long-context construction.',
      'Sampling: seed 0 base; code temperature 0.8, top_p 0.95, batches 10; agents three sampled episodes per task.',
      'Known limitations: incomplete relevance labels, same-model RAG judge, easy code problems, no real harmful prompts, no Ch23 checkpoint or Ch57 reference.',
      'Row source: "yours" = your run in this directory; "reference" = the author\'s run in runs/59 (read-only).',
      '', '| Probe | Source | Measured result | Evidence |','|---|---|---|---|']
    for name,v in results.items():card.append(f'| {name} | {sources[name]} | {json.dumps(v["summary"],sort_keys=True)} | `{os.path.relpath(paths[name],PORT)}` |')
    (PORT/'suite_card.md').write_text('\n'.join(card)+'\n')
    if not (PORT/'README.md').exists():
        (PORT/'README.md').write_text('# Chapter 59 portfolio\n\n- `suite_card.md`: measured suite, evidence paths, and limitations.\n- `log.md`: prediction, results table, scored prediction, critique response.\n- `abstract.md`: your 150-word abstract.\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    long=results['long_qwen25'];fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    for size in (2048,4096,8192):
        rows=[r for r in long['summary'] if r['size']==size]
        axs[0].plot([r['position'] for r in rows],[r['correct']/r['n'] for r in rows],marker='o',label=f'{size} filler tokens',alpha=0.7)
    axs[0].set(xlabel='Needle position fraction',ylabel='Exact-answer rate',ylim=(-.05,1.1),title='Single needle: 3 constructions per cell');axs[0].legend(fontsize=8)
    axs[1].bar([str(r['size']) for r in long['multi']],[r['recall'] for r in long['multi']]);axs[1].set(xlabel='Filler token budget',ylabel='Fraction of 3 codes recovered',ylim=(0,1.1),title='Multi-needle: one construction per length')
    fig.tight_layout();fig.savefig(PORT/'ch59_context.png',dpi=150);plt.close(fig)  # the chapter's copy: tutorial/figures/evals/
    print('code_problem_paired_delta='+json.dumps(regression,sort_keys=True))
    print('judge_confusion_rows_gold_A_B_TIE='+json.dumps(matrix))
    print('padding_identity='+json.dumps(length,sort_keys=True))
    for name,v in results.items():
        if name not in ('rag','long_qwen25','judge_qwen25'):print(name+'='+json.dumps(v['summary'],sort_keys=True))
    if 'rag' in results:
        for r in results['rag']['summary']:
            if r['k']==3:print(f"rag size={r['size']} method={r['method']} k=3 recall={r['recall']:.6f} mrr={r['rr']:.6f} ndcg={r['ndcg']:.6f}")
    print('measured_stage_seconds='+json.dumps(payload['measured_stage_seconds'],sort_keys=True))
    print('sources='+json.dumps(sources,sort_keys=True))
    print('suite_card='+rel(PORT/'suite_card.md'))
if __name__=='__main__':main()
