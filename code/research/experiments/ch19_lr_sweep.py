"""Matched short lab-GPT learning-rate sweep on the chapter's paper split."""
import torch
import torch.nn.functional as F
from rt3_common import cli, module, paper_data


def run(smoke=False):
    """Vary peak learning rate, holding initialization, batches and final evaluation fixed."""
    gpt, t = module('my_gpt'), module('train_gpt')
    tok, train, val = paper_data()
    steps = 2 if smoke else 100
    rows = []
    for seed in ([0] if smoke else [0, 1, 2]):
        for peak in [0.001, 0.003]:
            torch.manual_seed(seed)
            model = gpt.GPT(gpt.GPTConfig(tok.vocab_size, d_model=64, n_layers=2,
                n_heads=4, n_kv_heads=2, d_ff=176, max_seq_len=32))
            opt = t.make_optimizer(model, peak, 0.1)
            batches = torch.Generator().manual_seed(100 + seed)
            for step in range(steps):
                for group in opt.param_groups:
                    group['lr'] = t.lr_at(step, peak, peak / 10, min(10, steps), steps)
                x, y = t.get_batch(train, 32, 8, batches)  # (B,T)
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                x, y = t.get_batch(val, 32, 32, torch.Generator().manual_seed(1234))
                score = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
            rows.append(dict(seed=seed, peak_lr=peak, steps=steps, val_nats=round(score, 6)))
    return rows


def main(argv=None):
    return cli(run, 19, ['code/lab_gpt/my_gpt.py', 'code/lab_gpt/train_gpt.py',
                       'paper/attention_is_all_you_need.txt'], argv)

if __name__ == '__main__':
    main()
