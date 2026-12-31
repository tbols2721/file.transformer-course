"""Small, reproducible chapter arithmetic and mechanism probes; CPU only."""
import argparse,importlib.metadata,json,math
from pathlib import Path
from statistics import NormalDist
import numpy as np
from bootstrap_ci import ece,bootstrap_ci
from perplexity import windows
from contamination import overlap
from judge import parse_choice


def demo(name):
    if name=='windows':
        for start,end,first in windows(10,4,2):
            print('input positions',list(range(start,end)),'score targets',list(range(first,end)))
        losses=[-math.log(.5),-math.log(.25)]
        print('nll',sum(losses),'mean',np.mean(losses),'ppl',math.exp(np.mean(losses)),
              'bpb_for_3_bytes',sum(losses)/math.log(2)/3)
        print('UTF-8',len('é'),'character',len('é'.encode()),'bytes')
    elif name=='requests':
        base=Path(importlib.metadata.distribution('lm_eval').locate_file('lm_eval/tasks'))
        for path in ['hellaswag/hellaswag.yaml','arc/arc_easy.yaml','gsm8k/gsm8k.yaml']:
            print(path)
            for line in (base/path).read_text().splitlines():
                if any(line.startswith(k) for k in ['task:','output_type:','num_fewshot:','doc_to_choice:']): print(line)
        scores=np.log([.4,.3,.2,.1]); lengths=np.array([1,8,1,1])
        print('fixture_log_scores',scores.tolist())
        print('raw winner',int(scores.argmax()),'character-normalized winner',int((scores/lengths).argmax()))
        print('z_95',NormalDist().inv_cdf(.975))
        print('items_for_5pt_half_width_at_p_half',math.ceil(NormalDist().inv_cdf(.975)**2*.25/.05**2))
    elif name=='contamination':
        print('cross-document',json.dumps(overlap(['a b','c d'],['b c'],2)))
        print('same-document',json.dumps(overlap(['a b c d'],['b c'],2)))
    elif name=='judge':
        for text in ['A','B','TIE','A because it is longer','A or B']:
            print(repr(text),'->',parse_choice(text))
        print('fixture_win_rate',bootstrap_ci([1,1,0,.5]))
    elif name=='calibration':
        print('fixture',json.dumps(ece([.8,.8,.4,.4],[1,0,1,0],bins=2)))
    elif name=='card':
        path=Path('runs/42/eval.json'); card=json.loads(path.read_text())
        print('schema',card['schema_version'],'step',card['step'],'tokens',card['perplexity']['tokens'])
        print('checkpoint_sha256',card['checkpoint_sha256'])
        print('text_sha256',card['evaluation_sha256'])
        print('training_complete',card['complete_training'],'task_count',card['tasks']['n'])
        print('eval finite',math.isfinite(card['perplexity']['ppl']))
    else: raise ValueError(name)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('name',choices=['windows','requests','contamination','judge','calibration','card'])
    demo(ap.parse_args().name)
