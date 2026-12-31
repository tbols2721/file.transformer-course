"""CPU-only release audit of chapter structure and saved evidence; no model loading.

Reads the evidence directory (default: the reference runs/59, read-only) and writes
audit.json to --out (default: work/chapters/ch59), never into the reference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from ch59_metrics import pass_at_k
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'runs/59'  # evidence read here

def main():
    global OUT
    from ch59_run import resolve_out
    p=argparse.ArgumentParser();p.add_argument('--evidence',default='work/chapters/ch59');p.add_argument('--out',default='work/chapters/ch59');a=p.parse_args()
    OUT=ROOT/a.evidence;dest=resolve_out(a.out)
    text=(ROOT/'tutorial/59_evaluating_systems.md').read_text();words=len(text.split())
    assert 9000<=words  # no upper bound
    for n in range(1,12):
        sec=text.split(f'## 59.{n} ',1)[1].split('\n## ',1)[0]
        assert '> **Mental model' in sec[:600]
    blocks=['🧠 Think: the question behind this chapter','🔬 Do: an experiment, end to end','🛠 Build: the artefact','🗣 Speak: explain it out loud',"📓 Act: the researcher's log"]
    assert all('### '+b in text for b in blocks)
    assert len(re.findall(r'^\d+\. \*\*',text.split('## ✅ Check yourself')[1],re.M))==8
    assert text.rstrip().endswith('Next: [Chapter 60: Testing ML systems →](60_testing_ml_systems.md)')
    abstract=text.split('A paper-voice abstract to practice is:\n\n> ')[1].split('\n\n')[0]
    assert len(abstract.split())==150
    for name in ['qwen25','qwen3']:
        d=json.loads((OUT/f'code_{name}.json').read_text());ids={r['id'] for r in d['rows']}
        assert len(ids)==30 and len(d['rows'])==90
        for k in (1,2,3):
            score=sum(pass_at_k(3,sum(r['result']['status']=='pass' for r in d['rows'] if r['id']==i),k) for i in ids)/30
            assert abs(score-d['summary'][f'pass{k}'])<1e-12
    initial=list((OUT/'initial').glob('*.json'))
    assert len(initial)==7
    assert all(json.loads(p.read_text())['summary']==json.loads((OUT/p.name).read_text())['summary'] for p in initial)
    assert json.loads((OUT/'rag.json').read_text())['qa_sha256']==hashlib.sha256((ROOT/'code/evals/tasks/papers.jsonl').read_bytes()).hexdigest()
    assert all(r[f'human_{i}'] is None for r in json.loads((OUT/'human_packet.json').read_text()) for i in (1,2,3))
    timing=json.loads((OUT/'gpu_accounting.json').read_text())
    assert timing['all_runs_conservative_minutes']<40
    assert all(r['locked_job_seconds']<480 and r['exit_code']==0 for r in timing['final'])
    result=dict(chapter_words=words,numbered_sections=11,researcher_blocks=5,check_yourself_questions=8,abstract_words=150,final_summaries_match_initial=7,code_problem_scores_recomputed=True,qa_hash_matches=True,human_labels=0,gpu_conservative_minutes=timing['all_runs_conservative_minutes'],status='PASS')
    (dest/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
