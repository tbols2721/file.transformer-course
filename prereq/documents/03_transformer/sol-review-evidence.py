"""Independent audit of recorded protocol/evidence; no training or selection."""
from pathlib import Path
from collections import Counter
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys

folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
root=next(p for p in folder.parents if (p/'WORKSPACE_SCOPE.md').exists())
reject=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON '+value))
record=json.loads((folder/'results.json').read_text(),parse_constant=reject)
meta=json.loads((folder/'run_metadata.json').read_text(),parse_constant=reject)
assert record['source_hashes']['PROTOCOL.md']=='4abaeb109d9c815d57542fcbe52f47134509b2a5e071bb3fe071d30e5b9d2d69'
for name, expected in record['source_hashes'].items():
    path=root/'documents/02_adam/adam.py' if name=='adam.py' else folder/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, name
splits=record['split_sources']
assert list(splits)==['train','validation','test']
assert [len(rows) for rows in splits.values()]==[160,48,48]
assert set(tuple(row) for rows in splits.values() for row in rows)==set(itertools.product(range(1,5),repeat=4))
assert meta['updates']==1800 and meta['training_examples']==57600 and meta['training_target_tokens']==230400
assert meta['OPENBLAS_NUM_THREADS']==meta['OMP_NUM_THREADS']=='1'
assert [r['seed'] for r in record['runs']]==[0,1,2]
for run in record['runs']:
    assert run['parameter_count']==5621
    assert len(run['mini_batch_losses'])==600 and all(math.isfinite(x) and x>=0 for x in run['mini_batch_losses'])
    assert [c['update'] for c in run['checkpoints']]==[0,100,200,400,600]
    for metric_group in ['final','source_rotated_control']:
        for split,metric in run[metric_group].items():
            n=len(splits[split])
            assert math.isfinite(metric['cross_entropy']) and metric['cross_entropy']>=0
            assert 0<=metric['exact_accuracy']<=metric['token_accuracy']<=1
            assert abs(metric['exact_accuracy']*n-round(metric['exact_accuracy']*n))<1e-12
            assert abs(metric['token_accuracy']*4*n-round(metric['token_accuracy']*4*n))<1e-12
baseline=record['baselines']
counts=[Counter(tuple(reversed(row))[j] for row in splits['train']) for j in range(4)]
probabilities=[[(count[token]+1)/164 for token in range(1,5)] for count in counts]
assert probabilities==baseline['position_probabilities']
guess=[max(range(1,5),key=lambda token:counts[j][token]+1) for j in range(4)]
assert guess==baseline['position_argmax']
for split,rows in splits.items():
    target=[list(reversed(row)) for row in rows]
    for name,predict in [('identity',rows),('position_marginal',[guess for _ in rows])]:
        correct=[sum(a==b for a,b in zip(p,y)) for p,y in zip(predict,target)]
        expected={'token_accuracy':sum(correct)/(4*len(rows)),'exact_accuracy':sum(c==4 for c in correct)/len(rows)}
        for key,value in expected.items():assert baseline['splits'][split][name][key]==value
    expected_ce=-sum(math.log(probabilities[j][row[j]-1]) for row in target for j in range(4))/(4*len(rows))
    assert abs(expected_ce-baseline['splits'][split]['position_marginal']['cross_entropy'])<1e-14
controls=record['structural_controls']
assert controls=={'future_mask_control_detected':True,'unshifted_identity_accuracy':1.0,'shifted_identity_accuracy':0.0,'right_shift_control_detected':True}
blocks=re.findall(r'```python\n(.*?)\n```',(folder/'TUTORIAL.md').read_text(),re.S)
fixtures=json.loads((folder/'example_stdout.json').read_text())
assert len(blocks)==len(fixtures)==4
for i,(source,fixture) in enumerate(zip(blocks,fixtures),start=1):
    assert fixture['block']==i
    result=subprocess.run([sys.executable,'-B','-'],input=source,text=True,capture_output=True,check=True,cwd='/tmp')
    assert result.stdout==fixture['stdout'] and not result.stderr
print('PASS: accepted protocol/source hashes; all 256 source rows and protected split sizes; all 3 seed inventories/counts/finite metrics; independently recomputed baselines; controls; 4 exact Python stdout fixtures.')
print('results.json SHA256:',hashlib.sha256((folder/'results.json').read_bytes()).hexdigest())
