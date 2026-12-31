"""Run the existing mixed-precision experiment, redirecting only its figure path."""
from rt6_common import chapter, cli
import json
from unittest.mock import patch


def experiment(out, smoke, device):
    """Same seeded GPT and batches across precision arms; original training loop."""
    precision = chapter('numerics', 'mixed_precision_train')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    savefig = Figure.savefig
    with patch.object(Figure, 'savefig',
                      lambda fig, path, *a, **kw: savefig(fig, out/'precision.png', *a, **kw)):
        precision.run(device, 2 if smoke else 60, out)
    return json.loads((out/'training.json').read_text())


def summarize(r):
    return 'mode steps first_loss last_loss ms_per_step peak_MiB skipped\n' + '\n'.join(
        f"{name} {r['steps']} {v['losses'][0]:.6f} {v['losses'][-1]:.6f} {v['ms_per_step']:.3f} "
        f"{v['peak_MiB'] if v['peak_MiB'] is not None else 'CPU:n/a'} {v['skipped']}"
        for name, v in r['results'].items())


def main(argv=None):
    return cli(40, experiment, summarize, argv, gpu=True)


if __name__ == '__main__':
    main()
