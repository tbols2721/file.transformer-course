"""Synthetic rank-controlled teacher, using the actual chapter LoRALinear class."""
import copy
import math
import torch
import torch.nn as nn
from rt2_common import definitions, finish
SOURCES = ['11_linear_algebra_lora.py']


def run(smoke=False):
    """Fit a known rank-four update with paired data, fixed steps and three seeds."""
    cls = definitions(SOURCES[0], ['LoRALinear'], dict(torch=torch, nn=nn, math=math)).LoRALinear
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        torch.manual_seed(seed)
        base = nn.Linear(16,16,bias=False)
        delta = torch.randn(16,4) @ torch.randn(4,16) / 16  # (Dout,Din), rank <=4
        train, test = torch.randn(64,16), torch.randn(64,16)  # (N,Din)
        with torch.no_grad():
            target = train @ (base.weight+delta).T  # (N,Dout)
            heldout = test @ (base.weight+delta).T
            baseline = float((base(test)-heldout).square().mean())
        for rank in (1,4,8):
            torch.manual_seed(seed+100)
            model = cls(copy.deepcopy(base),rank,2*rank)
            opt = torch.optim.Adam([model.A,model.B],lr=.03)
            for _ in range(8 if smoke else 200):
                loss = (model(train)-target).square().mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                error = float((model(test)-heldout).square().mean())
                merged = float((model.merged()(test)-model(test)).abs().max())
            rows.append(dict(seed=seed, rank=rank, steps=8 if smoke else 200,
                             trainable=model.A.numel()+model.B.numel(), base_mse=baseline,
                             heldout_mse=error, merge_max_error=merged))
            assert base.weight.grad is None and merged < 1e-5 and math.isfinite(error)
    return rows


def main(argv=None):
    return finish(17, run, SOURCES, argv)

if __name__ == '__main__':
    main()
