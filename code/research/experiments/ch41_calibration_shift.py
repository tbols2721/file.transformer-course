"""RTN versus toy GPTQ on real saved activations and a scale-shift stress test."""
from rt6_common import ROOT, chapter, cli, digest
import numpy as np
import torch


def experiment(out, smoke, device):
    """Freeze weights and quantizers, then change the held-out input distribution."""
    quant = chapter('quant', 'quantize_basics')
    gptq = chapter('quant', 'gptq_toy')
    if smoke:
        rng = np.random.default_rng(0)
        w, x = rng.normal(size=(4, 8)), rng.normal(size=(32, 8))
        source = 'seeded CPU fixture'
    else:
        path = ROOT/'runs/41/layer.pt'
        data = torch.load(path, map_location='cpu', weights_only=True)
        w = data['w'][:64, :128].double().numpy()  # (out,in)
        x = data['x'][:, :128].double().numpy()  # (tokens,in)
        source = dict(path=str(path.relative_to(ROOT)), sha256=digest(path))
    calibration, held = np.split(x, 2)  # (tokens/2,in) each
    shifted = held.copy()
    shifted[:, ::2] *= 8  # deterministic stress, not a natural deployment corpus
    reconstructed = dict(RTN=quant.dequantize(quant.quantize(w, bits=4, layout='channel')),
                         GPTQ=gptq.obs_round(w, calibration))
    rows = []
    for name, approx in reconstructed.items():
        row = dict(method=name, weight_mse=float(np.mean((w-approx)**2)))
        for split, inputs in [('calibration', calibration), ('held', held), ('shifted', shifted)]:
            row[split] = float(np.mean((inputs@(w-approx).T)**2))
        rows.append(row)
    return dict(source=source, rows=rows, shape=list(w.shape), stress_multiplier=8)


def summarize(r):
    return 'method weight_MSE calibration_output_MSE held_output_MSE shifted_output_MSE\n' + '\n'.join(
        f"{v['method']} {v['weight_mse']:.8g} {v['calibration']:.8g} {v['held']:.8g} {v['shifted']:.8g}" for v in r['rows'])


def main(argv=None):
    return cli(41, experiment, summarize, argv)


if __name__ == '__main__':
    main()
