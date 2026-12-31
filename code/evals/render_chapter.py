"""Insert measured tables and exact log excerpts into the authored chapter.

Historical author tool. The chapter has been edited by hand since (walkthrough 4: reader
paths, download step, prediction guards), so regenerating it from runs/58/chapter_template.md
would discard those edits. It therefore refuses to run unless --force is given.
"""
import json
import sys
from pathlib import Path
from harness import ROOT

def fence(text): return '```text\n'+text.strip()+'\n```'
def pct(x): return f'{100*x:.1f}%'
def ci(v): return f"{pct(v['mean'])} [{pct(v['low'])}, {pct(v['high'])}]"
def main():
    if '--force' not in sys.argv[1:]:
        raise SystemExit('render_chapter.py would overwrite the hand-edited chapter; rerun with --force only if you mean it')
    path=ROOT/'tutorial/58_building_evals_from_scratch.md'; template=ROOT/'runs/58/chapter_template.md'
    if not template.exists(): template.write_text(path.read_text())
    text=template.read_text(); stats=json.loads((ROOT/'runs/58/statistics.json').read_text())
    fm='| Response format, same Qwen3 items | N | Accuracy and item-bootstrap 95% CI |\n|---|---:|---|\n'
    for k,v in stats['formats'].items(): fm+=f"| {k.replace('_',' ')} | {v['n']} | {ci(v)} |\n"
    main_table='| Model | Task | Correct / N | Accuracy and item-bootstrap 95% CI | Length finishes |\n|---|---|---:|---|---:|\n'
    groups='| Model | Task | Group-mean accuracy and 95% CI | Groups |\n|---|---|---|---:|\n'
    for row in stats['table']:
        main_table+=f"| {row['model']} | {row['task']} | {row['successes']} / {row['n']} | {ci(row['bootstrap'])} | {row['truncated']} |\n"
        if row['task']!='arithmetic': groups+=f"| {row['model']} | {row['task']} | {ci(row['group_ci'])} | {row['group_ci']['n']} |\n"
    j=stats['judge']; judge='| Programmatic decision | Judge PASS | Judge FAIL |\n|---|---:|---:|\n'
    judge+=f"| Pass | {j['TP']} | {j['FN']} |\n| Fail | {j['FP']} | {j['TN']} |\n\n"
    judge+=f"Valid judgments: {j['valid']}; invalid: {j['invalid']}. Agreement: {ci(j['agreement_ci'])}. Marginal chance agreement: {j['chance_agreement']:.6f}; kappa: {j['kappa']:.6f}."
    paired='| Task | Qwen3 wins | Qwen3 losses | Ties | Paired difference and 95% CI | Exact two-sided p |\n|---|---:|---:|---:|---|---:|\n'
    for k,v in stats['paired'].items(): paired+=f"| {k} | {v['wins']} | {v['losses']} | {v['ties']} | {ci(v['paired_bootstrap'])} | {v['exact_sign_p']:.8g} |\n"
    abstract=('We constructed local evaluations for arithmetic, instruction following, and supplied-context paper question answering. '
      'The item banks contained 200, 60, and 40 examples, respectively. '
      'A dependency-light harness preserved model responses, scoring contracts, failures, and uncertainty estimates. '
      'Under the frozen arithmetic parser, Qwen2.5 achieved 60.0% accuracy and Qwen3 achieved 36.5%. '
      'A post-hoc diagnostic removing bold Markdown markers left Qwen2.5 unchanged but raised Qwen3 to 92.0%, demonstrating strong construct sensitivity to answer formatting. '
      'The local model judge agreed with programmatic paper-answer decisions on 61.25% of valid judgments. '
      'An lm-eval cross-check produced different responses despite matching prompts; matching its batching order reproduced its outputs. '
      'These findings characterize specific authored tasks and execution settings, rather than general model capability. '
      'Item dependence, limited coverage, incomplete contamination knowledge, and pending independent human verification constrain broader interpretation. '
      'The artifacts support auditable replication and motivate preregistered normalization policies, source-aware uncertainty, and fresh confirmation items before real world deployment decisions.')
    assert len(abstract.split())==150,len(abstract.split())
    values={'FORMAT_TABLE':fm,'MAIN_TABLE':main_table,'GROUP_TABLE':groups,'JUDGE_TABLE':judge,'PAIRED_TABLE':paired,
            'PYTEST_OUTPUT':fence((ROOT/'runs/58/pytest.log').read_text()),
            'PORTFOLIO_OUTPUT':fence((ROOT/'runs/58/portfolio.log').read_text()),'ABSTRACT':abstract,
            'BATCH_OUTPUT':fence(next(x for x in (ROOT/'runs/58/batch_probe.log').read_text().splitlines() if x.startswith('{'))),
            'BATCH_INTERPRETATION':'Changing only item ordering makes our runner obtain 0.62 accuracy and match every lm-eval response. The ordering intervention therefore accounts for the observed cross-tool difference in this run.'}
    for label,key in [('qwen25','QWEN25_OUTPUT'),('qwen3','QWEN3_OUTPUT')]:
        values[key]=fence('\n'.join(x for x in (ROOT/f'runs/58/{label}.log').read_text().splitlines() if x.startswith('{')))
    for key,value in values.items(): text=text.replace('{{'+key+'}}',value)
    assert '{{' not in text
    text=text.replace('a explicitly **post-hoc diagnostic**','an explicitly **post-hoc diagnostic**')
    path.write_text(text)
    (ROOT/'runs/research/reference/ch58/abstract.md').write_text(abstract+'\n')
    print(json.dumps({'chapter_words':len(text.split()),'abstract_words':len(abstract.split()),'unfilled_markers':0},sort_keys=True))
if __name__=='__main__': main()
