"""Final CPU structural and evidence audit; only Chapter 58 artifacts."""
import hashlib
import json
import re
from pathlib import Path
from harness import ROOT,load_task,digest
from scorers import SCORERS


def main():
    chapter=ROOT/'tutorial/58_building_evals_from_scratch.md'; text=chapter.read_text(); count=len(text.split())
    assert 9000<=count<=13000,count
    assert text.rstrip().endswith('Next: [Chapter 59: Evaluating systems →](59_evaluating_systems.md)')
    headings=['🧠 Think: the question behind this chapter','🔬 Do: an experiment, end to end','🛠 Build: the artefact',
              '🗣 Speak: explain it out loud',"📓 Act: the researcher's log"]
    for h in headings: assert text.count('### '+h)==1,h
    for n in range(1,10):
        section=text.split(f'## 58.{n} ',1)[1]
        assert '> **Mental model**' in section[:500],n
    assert '{{' not in text
    checked=0
    for label in ['qwen25','qwen3']:
        for name in ['arithmetic','instructions','papers']:
            task,items=load_task(ROOT/'code/evals/tasks/registry.json',name)
            report=json.loads((ROOT/f'runs/58/{label}/{name}/report.json').read_text())
            assert len(items)==report['n']==len(report['rows'])
            for item,row in zip(items,report['rows']):
                assert item['id']==row['id'] and digest(item)==row['item_sha256']
                assert SCORERS[task['scorer']](row['response']['text'],item)==row['score']
                checked+=1
            assert sum(r['score'] for r in report['rows'])/report['n']==report['accuracy']['mean']
            for filename,sha in report['code_sha256'].items():
                saved=ROOT/'runs/58/source_versions'/f'{Path(filename).stem}-{sha}.py'
                assert saved.is_file() and hashlib.sha256(saved.read_bytes()).hexdigest()==sha
    links=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in target or target.startswith('#'): continue
        path=target.split('#')[0]
        assert (chapter.parent/path).exists(),target
        links.append(target)
    portfolio=json.loads((ROOT/'runs/research/reference/ch58/manifest.json').read_text())
    drift=[]
    for r in portfolio:
        # The author bundle moved to runs/research/reference/ch58 (walkthrough 4); its manifest
        # keeps the original copy paths. Copies must match; later source edits are reported.
        copy=str(Path('runs/research/reference/ch58') / r['copy'].split('/ch58/', 1)[1])
        assert hashlib.sha256((ROOT/copy).read_bytes()).hexdigest()==r['sha256'],copy
        if hashlib.sha256((ROOT/r['source']).read_bytes()).hexdigest()!=r['sha256']: drift.append(r['source'])
    assert len((ROOT/'runs/research/reference/ch58/abstract.md').read_text().split())==150
    print(json.dumps({'chapter_words':count,'researcher_blocks':len(headings),'recomputed_scores':checked,
                      'local_links':len(links),'portfolio_hashes':len(portfolio),'sources_changed_since_bundle':drift,'status':'PASS'},sort_keys=True))
if __name__=='__main__': main()
