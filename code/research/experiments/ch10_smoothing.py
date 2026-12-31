"""Compare objectives on the chapter's four-class confidence sweep."""
import torch
from rt2_common import module, finish
SOURCES = ['transformer.py']


def run(smoke=False):
    """Exact distribution sweep: no training or random sampling."""
    loss = module(SOURCES[0]).label_smoothed_loss
    rows = []
    for confidence in (0.7, 0.9, 0.99):
        p = torch.tensor([confidence] + [(1-confidence)/3]*3, dtype=torch.float64)  # (V,)
        logits, target = p.log()[None, None], torch.tensor([[0]])  # (B,T,V), (B,T)
        plain = float(loss(logits, target, eps=0, pad_idx=-1))
        smooth = float(loss(logits, target, eps=.1, pad_idx=-1))
        builtin = float(torch.nn.functional.cross_entropy(logits.flatten(0,1), target.flatten(), label_smoothing=.1))
        rows.append(dict(p_correct=confidence, plain_nats=plain, exclude_correct_nats=smooth, builtin_nats=builtin))
    assert rows[2]['plain_nats'] < rows[1]['plain_nats']
    assert rows[1]['exclude_correct_nats'] < rows[2]['exclude_correct_nats']
    return rows


def main(argv=None):
    return finish(10, run, SOURCES, argv)

if __name__ == '__main__':
    main()
