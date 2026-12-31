"""Train ViT on paired images with identical patch bags but opposite spatial labels."""
from copy import deepcopy
import torch
import torch.nn.functional as F
from rt3_common import cli, module


def paired_data(m, n, seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(n,4,4,generator=g)*0.1  # (B,N,P*P), independent patch noise
    p[:,0] += 1.0
    # Opposite labels have exactly the same pixels within patches, permuted.
    x = m.unpatchify(torch.cat([p,p[:,[3,1,2,0]]]),2)
    y = torch.cat([torch.zeros(n),torch.ones(n)]).long()
    return x,y


def run(smoke=False):
    """Evaluate spatial generalization and invariance on fresh paired patch noise."""
    m = module('18_vision_transformer')
    x,y = paired_data(m,32,100)
    xt,yt = paired_data(m,64,101)
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        torch.manual_seed(seed)
        base = m.ViT(image_size=4,patch=2,d_model=32,n_layers=2,n_heads=4,d_ff=64,n_classes=2)
        for use_pos in [False,True]:
            model = deepcopy(base)
            if not use_pos:
                model.pos = None
            opt = torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=0.01)
            for _ in range(2 if smoke else 150):
                loss = F.cross_entropy(model(x),y)
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                logits = model(xt)
                acc = float((logits.argmax(-1)==yt).float().mean())
                gap = float((logits[:64]-logits[64:]).abs().max())
                rows.append(dict(seed=seed,positions=use_pos,train_acc=round(float(
                    (model(x).argmax(-1)==y).float().mean()),6),test_acc=round(acc,6),
                    paired_logit_gap=f'{gap:.3e}'))
    return rows


def main(argv=None):
    return cli(run, 26, ['code/18_vision_transformer.py','code/transformer.py'], argv)

if __name__ == '__main__':
    main()
