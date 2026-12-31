"""Select on calibration windows; intervene on disjoint evaluation windows."""
import contextlib
import io
import torch
import torch.nn.functional as F
from rt3_common import cli, module


def run(smoke=False):
    """Compare the highest and lowest previous-token heads in the same layer."""
    m = module('13_interpretability')
    with contextlib.redirect_stdout(io.StringIO()):
        model, _, _, val, _ = m.train_tiny_gpt(steps=1 if smoke else 150,
                                             block=32, batch_size=8, seed=0)
    # Disjoint positions within the chapter's validation tail; no selection on loss.
    xcal = torch.stack([val[i:i+32] for i in range(0, 512, 32)])
    x = torch.stack([val[i:i+32] for i in range(1024, 2048, 32)])
    y = torch.stack([val[i+1:i+33] for i in range(1024, 2048, 32)])
    with torch.no_grad():
        scores = m.prev_token_score(m.tiny_gpt_attentions(model, xcal))
        layer, head = divmod(int(scores.argmax()), scores.shape[1])
        control = int(scores[layer].argmin())
        baseline = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
        rows = []
        for label, h in [('selected', head), ('control', control)]:
            for mode in ['zero', 'mean']:
                def hook(mod, inputs):
                    z = inputs[0].clone()  # (B,T,H*Dk), before output projection
                    slab = z[..., h*32:(h+1)*32]
                    slab.copy_(0 if mode == 'zero' else slab.mean(dim=1, keepdim=True))
                    return (z,)
                handle = model.blocks[layer].attn.w_o.register_forward_pre_hook(hook)
                try:
                    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                finally:
                    handle.remove()
                restored = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                assert restored == baseline
                rows.append(dict(arm=label, head=f'L{layer}H{h}', mode=mode,
                    prev=round(scores[layer,h].item(), 6), intact_nats=round(baseline, 6),
                    ablated_nats=round(loss, 6), delta_nats=round(loss-baseline, 6)))
    return rows


def main(argv=None):
    return cli(run, 20, ['code/13_interpretability.py', 'code/03_train_tiny_gpt.py',
                       'code/transformer.py', 'paper/attention_is_all_you_need.txt'], argv)

if __name__ == '__main__':
    main()
