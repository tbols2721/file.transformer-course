"""Chapter 59 scorer plugins and lossless replay through the existing Chapter 58 harness."""
import argparse
import hashlib
import json
from pathlib import Path
import ch59_run as R
from ch59_run import ROOT,REF,rel,parse_choice,pair_prompt
from harness import run,SCORERS,digest


def judge_vote(text,item):
    choice=parse_choice(text)
    return float(choice is not None and choice==item['references'][0])


class RubricJudge:
    """Pointwise binary reference comparison, with inspectable per-item judge records.

    generate(prompt) is a user-supplied callable. The harness scorer registry is
    extended in memory; never rewrite Ch58's source or evaluate raw judge text.
    """
    def __init__(self,generate):self.generate=generate;self.records=[]
    def __call__(self,text,item):
        gold=item['references'][0]
        raw=self.generate(pair_prompt(item['metadata']['question'],gold,text))
        vote=parse_choice(raw)
        self.records.append({'id':item['id'],'raw':raw,'choice':vote})
        # TIE means response is at least as good as the exact reference for this rubric.
        return float(vote in ('B','TIE'))


class Replay:
    def __init__(self,rows,source):
        self.values={r['id']:r['response'] for r in rows}
        self.identity={'model':'measured-judge-replay','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'adapter':'ch59-replay-v1'}
    def generate(self,items,params):
        return [dict(text=self.values[i['id']]['text'],tokens=self.values[i['id']]['output_tokens'],finish_reason=self.values[i['id']]['finish_reason']) for i in items]


def main():
    p=argparse.ArgumentParser(description='Replay measured judge verdicts and translation fixtures through the Ch58 harness.')
    p.add_argument('--out',default='work/chapters/ch59',help='output directory (default: yours; runs/59 is the reference)')
    p.add_argument('--source',help='judge_qwen25.json to replay (default: yours in --out if present, else the reference runs/59 file)')
    a=p.parse_args();OUT=R.set_out(a.out)
    source=Path(a.source) if a.source else (OUT/'judge_qwen25.json' if (OUT/'judge_qwen25.json').exists() else REF/'judge_qwen25.json')
    source=source if source.is_absolute() else ROOT/source
    print(json.dumps({'replay_source':rel(source),'out':rel(OUT)}),flush=True)
    raw=json.loads(source.read_text());rows=[r for r in raw['rows'] if r['probe']=='original' and not r['swap']]
    items=[dict(id=r['id'],task='judge_calibration',split='test',prompt=r['response']['prompt'],references=[r['reference']],metadata={'group':r['id'],'question':r['response']['prompt']}) for r in rows]
    SCORERS['ch59_judge_vote']=judge_vote
    run({'scorer':'ch59_judge_vote','version':'1.0'},items,Replay(rows,source),{'mode':'replay','source':digest(raw)},OUT/'harness_judge',OUT/'harness_cache')
    # Metric fixtures use the exact same orchestration and a metric-specific scorer.
    from sacrebleu.metrics import CHRF
    translations=[('Ein Mann fährt Fahrrad.','Ein Mann fährt Fahrrad.'),('Die Katze sitzt auf der matte.','Die Katze sitzt auf der Matte.'),('Hallo , Welt !','Hallo, Welt!'),('Ein Kind spielt im Park .','Ein Kind spielt im Park.')]
    SCORERS['ch59_sentence_chrf']=lambda text,item: CHRF().sentence_score(text,item['references']).score/100
    its=[dict(id=f'translation{i}',prompt='Translate the source.',references=[ref],metadata={}) for i,(_,ref) in enumerate(translations)]
    class TranslationReplay:
        identity={'model':'authored-translation-fixture','version':1}
        def generate(self,items,params):return [dict(text=translations[int(x['id'][11:])][0],tokens=None,finish_reason='fixture') for x in items]
    run({'scorer':'ch59_sentence_chrf'},its,TranslationReplay(),{'mode':'fixture'},OUT/'harness_translation',OUT/'translation_cache')
    from translation import score
    result=score([x[0] for x in translations],[x[1] for x in translations])
    (OUT/'translation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'corpus_BLEU':result[0]['score'],'corpus_chrF':result[-1]['score'],'checkpoint':'unverified: Ch23 checkpoint absent'}))
if __name__=='__main__':main()
