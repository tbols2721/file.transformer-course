"""BLEU/chrF metric sensitivity; score real hypotheses if paths are supplied."""
import argparse,json
from pathlib import Path
from sacrebleu.metrics import BLEU,CHRF


def score(hyps,refs):
    if not hyps or len(hyps)!=len(refs): raise ValueError('aligned nonempty hypothesis/reference lines required')
    rows=[]
    for tokenizer in ['13a','none','intl']:
        for lower in [False,True]:
            metric=BLEU(tokenize=tokenizer,lowercase=lower)
            result=metric.corpus_score(hyps,[refs])
            rows.append({'metric':'BLEU','score':result.score,'tokenizer':tokenizer,'lowercase':lower,
                         'signature':str(metric.get_signature()),'precisions':result.precisions,
                         'bp':result.bp,'sys_len':result.sys_len,'ref_len':result.ref_len})
    metric=CHRF(); result=metric.corpus_score(hyps,[refs])
    rows.append({'metric':'chrF','score':result.score,'signature':str(metric.get_signature())})
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--hyp'); ap.add_argument('--ref'); ap.add_argument('--out',required=True)
    a=ap.parse_args()
    if bool(a.hyp)!=bool(a.ref): raise ValueError('provide BOTH --hyp and --ref')
    # A metric experiment with hand-authored strings, not a model translation claim.
    hyps=Path(a.hyp).read_text().splitlines() if a.hyp else [
        'Ein mann fährt Fahrrad.', 'Die Katze sitzt auf der matte.', 'Hallo , Welt !',
        'Ein Kind spielt im Park .']
    refs=Path(a.ref).read_text().splitlines() if a.ref else [
        'Ein Mann fährt Fahrrad.', 'Die Katze sitzt auf der Matte.', 'Hallo, Welt!',
        'Ein Kind spielt im Park.']
    result={'source':'files' if a.hyp else 'hand-authored metric fixture','hypotheses':hyps,'references':refs,'results':score(hyps,refs)}
    Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    for r in result['results']: print(json.dumps(r))


if __name__=='__main__': main()
