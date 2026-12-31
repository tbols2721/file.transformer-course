"""Run the frozen notebook demonstration once; preserve first source/observations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import reference as r
import training as t
import decoding as d

HERE=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_metrics(data,rule):
    exact=correct=total=0
    for source,label in zip(data['source'],data['targets']):
        reference=label[label!=0].tolist(); predicted=list(rule(source))
        exact+=int(predicted==reference)
        correct+=int(sum(a==b for a,b in zip(predicted,reference)));total+=len(reference)
    return dict(exact=exact,examples=len(data['source']),token_matches=correct,reference_tokens=total)


def observe():
    sources={name:sha(HERE/name) for name in ['DEMO_PROTOCOL.md','reference.py','reference_provenance.json','backward.py','training.py','decoding.py','record_demo.py']}
    # Save the declaration before executing anything that trains or reports labels.
    preflight=dict(protocol_sha256=sources['DEMO_PROTOCOL.md'],source_sha256=sources,
                   runtime=dict(executable=sys.executable,python=sys.version.split()[0],numpy=np.__version__))
    assert np.__version__=='2.5.3'
    partitions=t.reversal_partitions();config=r.make_config()
    before=t.evaluate_teacher_forced(r.initialize(config,701),config,partitions['train'])
    start=time.perf_counter()
    params,state,trace=t.train_fixed(config,partitions['train'])
    elapsed=time.perf_counter()-start
    final={role:t.evaluate_teacher_forced(params,config,data) for role,data in partitions.items()}
    generated={role:d.generation_metrics(params,config,data) for role,data in partitions.items()}
    counts=Counter(tuple(row[row!=0]) for row in partitions['train']['targets'])
    constant=min(counts,key=lambda key:(-counts[key],key))
    baselines={role:dict(constant=fixed_metrics(data,lambda source:constant),unchanged=fixed_metrics(data,lambda source:list(source[source!=0])+[2])) for role,data in partitions.items()}
    corrupted=dict(partitions['test'],source=np.roll(partitions['test']['source'],1,axis=0))
    theta,names,shapes=t.pack(params)
    record=dict(preflight,schema='transformer_notebook_frozen_demo_v1',config=config,
                identities={role:data['identities'].tolist() for role,data in partitions.items()},
                initial_train_teacher_forced=before,final_teacher_forced=final,generated=generated,
                constant_target=dict(tokens=list(map(int,constant)),training_count=counts[constant]),baselines=baselines,
                rotated_test_source=dict(teacher_forced=t.evaluate_teacher_forced(params,config,corrupted),generated=d.generation_metrics(params,config,corrupted)),
                trace=trace,updates=state['step'],parameter_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
                parameter_inventory=[dict(name=name,shape=list(shape)) for name,shape in zip(names,shapes)],training_wall_seconds=elapsed)
    assert state['step']==120 and len(trace)==120
    return record


if __name__=='__main__':
    output=HERE/'demo_results.json'
    if output.exists():
        saved=json.loads(output.read_text());current=observe()
        # Wall time and argv/executable spelling are not numerical outcomes.
        for key in ['config','identities','initial_train_teacher_forced','final_teacher_forced','generated','constant_target','baselines','rotated_test_source','trace','updates','parameter_sha256','parameter_inventory']:
            if saved[key]!=current[key]:raise AssertionError('frozen replay mismatch: '+key)
        print('PASS: exact frozen numerical replay; first observation preserved')
    else:
        preflight=HERE/'demo_preflight.json'
        preflight.write_text(json.dumps(dict(protocol_sha256=sha(HERE/'DEMO_PROTOCOL.md'),source_sha256={name:sha(HERE/name) for name in ['DEMO_PROTOCOL.md','reference.py','reference_provenance.json','backward.py','training.py','decoding.py','record_demo.py']}),indent=2,sort_keys=True,allow_nan=False)+'\n')
        result=observe()
        output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
        print(json.dumps({key:result[key] for key in ['initial_train_teacher_forced','final_teacher_forced','generated','constant_target','training_wall_seconds']},indent=2,allow_nan=False))
