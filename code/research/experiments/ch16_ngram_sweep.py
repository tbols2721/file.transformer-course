"""Matched held-out byte likelihoods: model order versus additive smoothing."""
import math
import re
from rt2_common import ROOT, module, finish
SOURCES = ['10_information_theory.py']


def run(smoke=False):
    """Use a fixed 256-byte alphabet so held-out text cannot choose the vocabulary."""
    it = module(SOURCES[0])
    text = re.sub(r'\s+', ' ', (ROOT/'paper/attention_is_all_you_need.txt').read_text()).strip()
    ids = list(text.encode('utf-8'))
    if smoke:
        ids = ids[:3000]
    cut = int(.9*len(ids))
    train, val = ids[:cut], ids[cut:]
    rows = []
    for order in (1,2,3):
        for alpha in (.01,.1,1.):
            model = it.CharNGram(order,256,alpha).fit(train)
            bits = float(-model.log2_probs_on(val,2).mean())
            conf, correct = model.max_prob_on(val,2)
            ece,_ = it.expected_calibration_error(conf,correct)
            rows.append(dict(order=order, alpha=alpha, positions=len(val)-2, bits_per_byte=bits,
                             ppl_per_byte=2**bits, ece=ece))
            assert math.isfinite(bits) and bits > 0 and 0 <= ece <= 1
    return rows


def main(argv=None):
    return finish(16, run, SOURCES + ['../paper/attention_is_all_you_need.txt'], argv)

if __name__ == '__main__':
    main()
