"""Keep token count fixed while sweeping context length and saved tensor bytes."""
import torch
from rt3_common import cli, module


def run(smoke=False):
    """Count saved storage, not process RSS or GPU peak memory."""
    m = module('15_systems_memory_and_flops')
    torch.manual_seed(0)
    cfg = m.GPTConfig(104, d_model=64, n_layers=2, n_heads=4,
                      n_kv_heads=2, d_ff=176, max_seq_len=128)
    model = m.GPT(cfg)
    rows = []
    for B, T in ([(4,16), (2,32)] if smoke else [(16,16),(8,32),(4,64),(2,128)]):
        x = torch.randint(104, (B,T)); y = torch.randint(104, (B,T))
        with m.SavedBytes(model) as saved:
            loss = m.fwd_loss(model, x, y)
        expected = m.activation_bytes_formula(cfg, B, T)
        rows.append(dict(batch=B, context=T, tokens=B*T, saved_bytes=saved.bytes,
                         formula_bytes=expected, gap_bytes=saved.bytes-expected))
        loss.backward(); model.zero_grad(set_to_none=True)
    return rows


def main(argv=None):
    return cli(run, 22, ['code/15_systems_memory_and_flops.py', 'code/lab_gpt/my_gpt.py'], argv)

if __name__ == '__main__':
    main()
