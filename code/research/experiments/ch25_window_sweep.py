"""Matched weights and batches isolate attention-window changes in lab GPT."""
from copy import deepcopy
import torch
import torch.nn.functional as F
from rt3_common import cli, module, paper_data


def get_batch(data, block_size, batch_size, generator=None):
    """Random (B, T) windows and their shifted targets, with the window range this driver's reference
    rows were recorded with: starts 0..N-T-2. Chapter 19's `train_gpt.get_batch` later widened the
    range by one (sampler v2, starts 0..N-T-1, adding the last legal window). One extra start changes
    every seeded draw. Chapter 25's own script (code/17_efficient_attention.py) moved to v2 and its
    numbers were re-recorded; the Do-block reference table was not, so this driver hands `train_lm`
    this copy for its training and validation windows. One window out of tens of thousands is
    irrelevant to what the model learns."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)  # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])                               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])                       # (B, T)
    return x, y


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, n_batches, ctx, device="cpu"):
    """`train_gpt.estimate_loss` (fixed validation windows, generator seed 1234) on this file's
    recorded-range `get_batch`."""
    model.eval()
    g = torch.Generator().manual_seed(1234)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, generator=g)                     # (B, T), (B, T)
        x, y = x.to(device), y.to(device)
        with ctx:
            logits = model(x)                                                           # (B, T, V)
        losses.append(F.cross_entropy(logits.float().flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


def run(smoke=False):
    """Repeat full versus local attention, keeping initialization identical."""
    m = module('17_efficient_attention')
    shared = m.get_batch, m.estimate_loss
    m.get_batch, m.estimate_loss = get_batch, estimate_loss     # train_lm looks these names up in its module
    try:
        return sweep(m, smoke)
    finally:
        m.get_batch, m.estimate_loss = shared


def sweep(m, smoke):
    tok, train, val = paper_data()
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        base = m.build_model(tok.vocab_size,d=64,n_layers=2,d_ff=176,max_seq_len=64,seed=seed)
        for window in [64,8]:
            model = deepcopy(base)
            for block in model.blocks:
                old = block.attn
                block.attn = m.WindowedAttention(64,4,2,window)
                block.attn.load_state_dict(old.state_dict())
            best,last,_ = m.train_lm(model,train,val,block=64,batch=8,
                steps=2 if smoke else 150,lr=0.003,warmup=10,eval_batches=4,seed=seed,bf16=False)
            rows.append(dict(seed=seed,window=window,params=model.num_params(),
                             best_nats=round(best,6),last_nats=round(last,6)))
    return rows


def main(argv=None):
    return cli(run, 25, ['code/17_efficient_attention.py','code/lab_gpt/my_gpt.py',
                       'code/lab_gpt/train_gpt.py','paper/attention_is_all_you_need.txt'], argv)

if __name__ == '__main__':
    main()
