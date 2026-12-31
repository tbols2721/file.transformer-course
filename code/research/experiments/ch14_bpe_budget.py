"""BPE compression and coverage on an untouched suffix of the paper."""
import re
from rt2_common import ROOT, module, finish
SOURCES = ['08_bpe_from_scratch.py']


def run(smoke=False):
    """Fit only the prefix; report unknowns instead of pretending compression is lossless."""
    chapter = module(SOURCES[0])
    text = re.sub(r'\s+', ' ', (ROOT/'paper/attention_is_all_you_need.txt').read_text()).strip()
    if smoke:
        text = text[:3000]
    cut = text.rfind(' ', 0, int(.8*len(text)))
    train, heldout = text[:cut], text[cut:]
    sizes = (128,200) if smoke else (128,300,1000)
    fitted = chapter.BPETokenizer().train(train, max(sizes))
    base = len(fitted.id_to_token)-len(fitted.merges)
    rows = []
    for size in sizes:
        tok = fitted.truncated(size-base)
        ids = tok.encode(heldout)
        rows.append(dict(vocab=len(tok.id_to_token), heldout_chars=len(heldout), tokens=len(ids),
                         unk=ids.count(tok.unk_id), roundtrip=tok.decode(ids)==heldout))
        assert len(ids) and all(0 <= i < len(tok.id_to_token) for i in ids)
        assert (tok.unk_id not in ids) == (tok.decode(ids)==heldout)
    assert rows[-1]['tokens'] < rows[0]['tokens']
    return rows


def main(argv=None):
    return finish(14, run, SOURCES + ['../paper/attention_is_all_you_need.txt'], argv)

if __name__ == '__main__':
    main()
