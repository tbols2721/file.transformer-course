"""Choice-softmax calibration from logged ARC requests; no additional inference."""
import argparse,json
from pathlib import Path
import numpy as np
from bootstrap_ci import bootstrap_ci,ece


def from_samples(samples,bins=10):
    confidence=[]; correct=[]; rows=[]
    for s in samples:
        logits=np.array([float(r[0]) for r in s['filtered_resps']])
        probs=np.exp(logits-logits.max()); probs/=probs.sum()
        pred=int(probs.argmax()); gold=int(s['target'])
        confidence.append(float(probs[pred])); correct.append(float(pred==gold))
        rows.append({'id':s['doc_id'],'log_scores':logits.tolist(),'choice_probabilities':probs.tolist(),
                     'predicted':pred,'gold':gold,'confidence':confidence[-1],'correct':correct[-1]})
    if not rows: raise ValueError('no benchmark samples')
    return {'definition':'softmax over summed option log-likelihoods; closed-set proxy',
            'n':len(rows),'accuracy_ci':bootstrap_ci(correct),'mean_confidence':float(np.mean(confidence)),
            'calibration':ece(confidence,correct,bins),'rows':rows}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--samples',required=True); ap.add_argument('--out',required=True)
    a=ap.parse_args()
    paths=sorted(Path(a.samples).rglob('samples_arc_easy*.jsonl'))
    if len(paths)!=1: raise ValueError('require exactly one logged ARC-Easy run')
    samples=[json.loads(s) for s in paths[0].read_text().splitlines()]
    r=from_samples(samples); r['source']=str(paths[0])
    Path(a.out).write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ['rows','calibration']},indent=2))
    print('ece',r['calibration']['ece'])
    print('calibration',json.dumps(r['calibration']))
    print('first_sample',json.dumps(r['rows'][0]))


if __name__=='__main__': main()
