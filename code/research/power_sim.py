"""CPU power planning for independent Gaussian paired contrasts with KNOWN SD.

One contrast = baseline minus treatment loss, paired within a training seed.
The normal distribution of its mean is simulated directly (exact under this model).
This is not a t-test, an estimate of training variance, or evidence about a model.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np


def simulate(n: int, configs: int, delta: float, sigma: float, trials: int,
             seed: int = 0, alpha: float = 0.05) -> list[dict]:
    if n < 2 or configs < 1 or trials < 100:
        raise ValueError('need n >= 2, configs >= 1, trials >= 100')
    if not math.isfinite(delta) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('delta must be finite; sigma must be finite and positive')
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie strictly between zero and one')
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((trials, configs))  # (simulated studies, contrasts)
    shift = delta * math.sqrt(n) / sigma
    normal = NormalDist()
    rows = []
    for correction in ('none', 'bonferroni'):
        local_alpha = alpha if correction == 'none' else alpha / configs
        cutoff = normal.inv_cdf(1 - local_alpha / 2)
        if not math.isfinite(cutoff):
            raise ValueError('alpha/configs too small for floating-point quantiles')
        power = float(np.mean(np.abs(noise[:, 0] + shift) > cutoff))
        fwer = float(np.mean(np.any(np.abs(noise) > cutoff, axis=1)))
        theory = normal.cdf(-cutoff - shift) + 1 - normal.cdf(cutoff - shift)
        rows.append(dict(n=n, configs=configs, correction=correction,
                         power=power, null_any=fwer, analytic_power=theory,
                         mc_se=math.sqrt(power * (1-power) / trials)))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', nargs='+', type=int, default=[3, 10, 40])
    p.add_argument('--configs', nargs='+', type=int, default=[1, 8])
    p.add_argument('--delta', type=float, default=0.01)
    p.add_argument('--sigma', type=float, default=0.02)
    p.add_argument('--trials', type=int, default=20000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--out', type=Path, default=Path('work/chapters/ch52/power'))
    a = p.parse_args()
    rows = []
    try:
        for n in a.n:
            for k in a.configs:
                rows.extend(simulate(n, k, a.delta, a.sigma, a.trials, a.seed, a.alpha))
    except (ValueError, OverflowError) as exc:
        p.error(str(exc))
    a.out.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy()
    config['out'] = str(a.out)
    (a.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    with (a.out / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Gaussian known-SD simulation; delta={a.delta:g} sigma={a.sigma:g} trials={a.trials} seed={a.seed}')
    print(' n  k correction   power null_any analytic mc_se')
    for row in rows:
        print(f"{row['n']:2d} {row['configs']:2d} {row['correction']:10s} {row['power']:.4f} {row['null_any']:.4f} {row['analytic_power']:.4f} {row['mc_se']:.4f}")
    z = NormalDist().inv_cdf(1-a.alpha/2)
    if a.delta:
        n80 = math.ceil(((z + NormalDist().inv_cdf(.8))*a.sigma/abs(a.delta))**2)
        print(f'approx_n_for_80pct_single_contrast={n80}')
    print(f'independent_null_any_k8={1-(1-a.alpha)**8:.4f}')
    print(f'example_10_pairs_x_2_arms_x_0.25h={10*2*.25:.2f} Spark-hours (assumed run time)')
    print(f'example_project_ceiling={2+5+2+1+2:.2f} Spark-hours (planning allocation)')

if __name__ == '__main__':
    main()
