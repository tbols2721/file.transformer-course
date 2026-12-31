"""CPU-only final chapter contract and preserved-response checks."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=ROOT/'tutorial/57_nemotron.md';s=p.read_text();words=len(s.split())
assert 10000<=words,words  # no upper bound
assert all(re.search(rf'^## 57\.{i} ',s,re.M) for i in range(1,11))
for heading in ('🧠 Think: the question behind this chapter','🔬 Do: an experiment, end to end','🛠 Build: the artefact','🗣 Speak: explain it out loud',"📓 Act: the researcher's log"):
    assert s.count('### '+heading)==1,heading
assert s.rstrip().endswith('Next: [Chapter 38: Study guide: how to learn all of this →](38_study_guide.md)')
assert len(re.findall(r'^\d+\. \*\*',s.split('## ✅ Check yourself')[1],re.M))==8
missing=[]
for md in [p,ROOT/'code/nemotron/README.md',ROOT/'runs/57/REPORT.md',*list((ROOT/'runs/research/reference/ch57').glob('*.md'))]:
    for target in re.findall(r'\]\(([^)]+)\)',md.read_text()):
        if '://' in target:continue
        path=target.partition('#')[0]
        if path and not (md.parent/path).exists():missing.append((str(md),target))
assert not missing,missing
for label in ('dspark-01','none-01'):
    d=ROOT/'runs/57'/label;v=json.loads((d/'validation.json').read_text())
    assert len([t for t in v['tests'] if t['passed']])==7
    for t in v['tests']:
        if t['name']=='thinking':
            assert re.search(r'(?<!\d)17(?!\d)',t['response']['choices'][0]['message']['content'])
        if 'round_trip' in t['name']:
            assert re.search(r'(?<!\d)42(?!\d)',t['response']['second']['choices'][0]['message']['content'])
    b=json.loads((d/'benchmark.json').read_text())
    assert len(b['runs'])==6 and all(r['usage']['completion_tokens']==256 for r in b['runs'])
    assert len((d/'cleanup.txt').read_text().splitlines())==1
assert (ROOT/'runs/57/REPORT.md').read_text().rstrip().endswith('CH57 DONE')
print(f'chapter_words={words}; sections=10; researcher_blocks=5; check_yourself=8')
print('Relative file links: PASS; preserved validation/benchmark/cleanup contracts: PASS')
print('Chapter and report final-line contracts: PASS')
