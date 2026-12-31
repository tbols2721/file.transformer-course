"""Small non-perfect translation examples with inspectable sufficient counts."""
import json
from sacrebleu.metrics import BLEU,CHRF
bleu=BLEU().corpus_score(['a small red car .'],[['a small blue car .']])
chrf=CHRF(char_order=2).sentence_score('abcd',['abce'])
print(json.dumps(dict(bleu=dict(counts=bleu.counts,totals=bleu.totals,precisions=bleu.precisions,
    bp=bleu.bp,score=bleu.score,hand=100*(.8*.5*(1/6)*(1/8))**.25),
    chrf=dict(unigram_f=3/4,bigram_f=2/3,hand=100*((3/4+2/3)/2),score=chrf.score)),indent=2))
