"""Repeated shape/precision measurement using Chapter 28's warmed timer."""
import statistics
from rt4_common import chapter_module, cli, finish

def main(argv=None):
    args = cli('28', argv)
    import torch
    bench = chapter_module('bench_matmul')
    rows = []
    sizes = [64, 128] if args.smoke else [2048, 4096]
    trials, reps = (2, 2) if args.smoke else (3, 10)
    for trial in range(trials):
        # Reverse order between trials to expose a simple time/order confound.
        cases = [(n, label, dtype) for n in sizes for label,dtype in
                 [('fp32', torch.float32), ('bf16', torch.bfloat16)]]
        for n, label, dtype in (cases if trial % 2 == 0 else cases[::-1]):
            torch.manual_seed(0)
            seconds = bench.bench_one(n, dtype, args.device, reps)
            rows.append(dict(trial=trial, n=n, dtype=label, ms=seconds*1000,
                             tflops=2*n**3/seconds/1e12))
    output = f'device={args.device} torch={torch.__version__} trials={trials} reps={reps}\n'
    output += 'n dtype median_ms min_ms max_ms median_TFLOPS\n'
    for n in sizes:
        for label in ['fp32', 'bf16']:
            selected = [r for r in rows if r['n']==n and r['dtype']==label]
            times = [r['ms'] for r in selected]
            output += f"{n} {label} {statistics.median(times):.3f} {min(times):.3f} {max(times):.3f} {statistics.median(r['tflops'] for r in selected):.2f}\n"
    return finish(args, '28', rows, output, ['code/nvidia/bench_matmul.py'],
                  dict(seed=0, trials=trials, reps=reps, torch=torch.__version__))

if __name__ == '__main__':
    main()
