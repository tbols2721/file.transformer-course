"""Measure addition into .grad without confounding it with weight updates."""
import torch
from rt1_common import load, main as cli
SOURCES = ['code/00_neural_net_torch.py']

def run(smoke=False):
    """Reuse TinyNet and XOR data; hold every parameter fixed between backward calls."""
    m = load(SOURCES[0])
    torch.manual_seed(0)
    model = m.TinyNet().double()
    x = m.X.double()  # (batch=4, features=2)
    def backward():
        torch.nn.functional.cross_entropy(model(x), m.y).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])
    first = backward()
    second = backward()
    model.zero_grad(set_to_none=True)
    reset = backward()
    rows = [[name, float(g.norm()), float((g-first).abs().max())] for name, g in [('once',first), ('twice_no_clear',second), ('clear_then_once',reset)]]
    assert torch.allclose(second, 2*first, atol=1e-12, rtol=0)
    assert torch.equal(reset, first)
    return dict(columns=['arm', 'gradient_norm', 'max_delta_from_once'], rows=rows, chapter_stdout=m._rt1_stdout)

def main(argv=None):
    return cli(run, '04', SOURCES, argv)
if __name__ == '__main__':
    main()
