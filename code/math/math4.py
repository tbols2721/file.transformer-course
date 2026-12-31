"""CPU examples for Math Foundations 4. Each snippet is printed verbatim in the book."""
from __future__ import annotations
import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SNIPPETS = {
'events': '''import numpy as np
p = np.array([1, 2, 3, 4]) / 10
A, B = np.array([True, False, True, False]), np.array([False, False, True, True])
result = [p[A].sum(), p[B].sum(), p[A & B].sum(), p[A | B].sum()]
print(np.round(result, 6))''',
'counting': '''import numpy as np
from itertools import product
from math import comb
pairs = np.array(list(product(range(1, 7), repeat=2)))
print("sum seven", np.count_nonzero(pairs.sum(axis=1) == 7), "/", len(pairs))
print("two marked", comb(4, 2) * comb(6, 1), "/", comb(10, 3))''',
'conditional': '''import numpy as np
faces = np.arange(1, 7)
A, B = faces % 2 == 0, faces > 3
print("P(A|B)", np.count_nonzero(A & B) / np.count_nonzero(B))
print("P(B|A)", np.count_nonzero(A & B) / np.count_nonzero(A))
print("red then red", (3 / 5) * (2 / 4))''',
'bayes': '''import numpy as np
counts = np.array([[18, 2], [99, 1881]])  # disease rows, test columns
print("positive", counts[:, 0].sum())
print("posterior", counts[0, 0] / counts[:, 0].sum())
print("negative posterior", counts[0, 1] / counts[:, 1].sum())''',
'independence': '''import numpy as np
xy = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
x, y = xy.T
z = x ^ y
print("means", np.array([x.mean(), y.mean(), z.mean()]))
print("pair and triple", np.mean((x == 1) & (y == 1)), np.mean((x == 1) & (y == 1) & (z == 1)))''',
'random_variables': '''import numpy as np
x = np.array([0, 1, 1, 2])
p = np.bincount(x, minlength=3) / len(x)
print("pmf", p)
print("cdf", np.cumsum(p))
print("P(X<1)", np.mean(x < 1))''',
'density': '''import numpy as np
F = lambda x: np.clip(x, 0, 1) ** 2
print("density at .75", 2 * .75)
print("interval mass", F(.75) - F(.5))
print("moments", 2 / 3, 1 / 2, 1 / 2 - (2 / 3) ** 2)''',
'joint': '''import numpy as np
p = np.array([[2, 1, 3], [1, 3, 2]]) / 12
print("X marginal", p.sum(axis=1))
print("Y marginal", np.round(p.sum(axis=0), 6))
print("X given Y=1", p[:, 1] / p[:, 1].sum())
print("sum=2", p[0, 2] + p[1, 1])''',
'expectation': '''import numpy as np
x, p = np.array([-2, 1, 5]), np.array([1, 2, 1]) / 4
print("mean and second moment", p @ x, p @ (x*x))
print("affine mean", p @ (3*x - 4))
print("dependent sum", p @ (x - x))''',
'conditional_expectation': '''import numpy as np
x, p = np.array([0, 2, 4, 8]), np.array([1, 3, 2, 2]) / 8
m = np.array([p[:2] @ x[:2] / p[:2].sum(), p[2:] @ x[2:] / p[2:].sum()])
print("group means", m)
print("tower", np.array([.5, .5]) @ m, "direct", p @ x)''',
'variance': '''import numpy as np
x = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
print("mean variance sd", x.mean(), x.var(), x.std())
print("standardized", (x - x.mean()) / x.std())
print("scaled variance", (3*x + 2).var())''',
'covariance': '''import numpy as np
x = np.array([-1., 0., 1.])
y = x*x
cov = np.mean((x-x.mean()) * (y-y.mean()))
print("covariance", cov, "variances", x.var(), y.var())
print("joint versus product", np.mean((x == 0) & (y == 0)), np.mean(x == 0)*np.mean(y == 0))''',
'attention': '''import numpy as np
from itertools import product
qk = np.array(list(product([-1., 1.], repeat=4)))
scores = np.sum(qk[:, :2] * qk[:, 2:], axis=1)
print("mean raw variance scaled variance", scores.mean(), scores.var(), (scores/np.sqrt(2)).var())
print("self dot variance", np.sum(qk[:, :2]**2, axis=1).var())''',
'bernoulli': '''import numpy as np
x, p = np.array([0., 1.]), np.array([.75, .25])
print("mean variance", p @ x, p @ (x - p @ x)**2)
keep = .75
print("dropout mean variance", keep*(2/keep), keep*(2/keep)**2 - 2**2)''',
'categorical': '''import numpy as np
p = np.array([.5, .25, .25])
Y = np.eye(3)
print("one-hot mean", p @ Y)
print("covariance", np.diag(p) - np.outer(p, p))
print("smoothed target", .9*Y[0] + .1/3)''',
'binomial': '''import numpy as np
from math import comb
k = np.arange(5)
p = np.array([comb(4, int(j))*(1/3)**j*(2/3)**(4-j) for j in k])
print("pmf", np.round(p, 6))
print("total mean variance", np.round([p.sum(), p @ k, p @ (k-p @ k)**2], 6))''',
'uniform': '''import numpy as np
a, b = -1., 3.
u = np.array([0., .25, .5, .75])
print("mapped draws", a + (b-a)*u)
print("mean variance", (a+b)/2, (b-a)**2/12)
print("P(0<X<1)", 1/(b-a))''',
'gaussian': '''import numpy as np
from math import erf, sqrt
print("central masses", np.round([erf(k/sqrt(2)) for k in (1, 2, 3)], 6))
mu, sigma = 10., 2.
print("standardized 14", (14-mu)/sigma)
print("init sd for fan-in 4", np.sqrt(1/4))''',
'lln': '''import numpy as np
n, epsilon = 100, .1
print("Chebyshev bound", .25/(n*epsilon**2))
rng = np.random.default_rng(0)
x = rng.binomial(1, .5, size=10000)
print("prefix means", [float(x[:k].mean()) for k in (10, 100, 1000, 10000)])''',
'clt': '''import numpy as np
rng = np.random.default_rng(0)
means = rng.binomial(100, .2, size=20000) / 100
print("theoretical SE", np.sqrt(.2*.8/100))
print("measured mean SD", np.round([means.mean(), means.std(ddof=1)], 6))
print("within 1.96 SE", np.mean(np.abs(means-.2) <= 1.96*.04))''',
'sampling': '''import numpy as np
p, u = np.array([.5, .3, .2]), np.array([.1, .6, .9])
print("inverse cdf", np.searchsorted(np.cumsum(p), u, side="right"))
q = p**.5; q /= q.sum()
print("temperature 2", np.round(q, 6))
kept = p.copy(); kept[2] = 0; kept /= kept.sum()
print("top-2 / top-p=.75", kept)''',
'estimation': '''import numpy as np
x = np.array([0., 1., 1., 4.])
print("mean centered sum", x.mean(), np.sum((x-x.mean())**2))
print("divisors n and n-1", x.var(), x.var(ddof=1))
print("SE", x.std(ddof=1)/np.sqrt(len(x)))''',
'mle': '''import numpy as np
q, counts = np.array([.5, .25, .25]), np.array([3, 1, 0])
p = counts/counts.sum()
print("likelihood", np.prod(q**counts))
print("NLL and nCE", -np.log(np.prod(q**counts)), -counts.sum()*(p @ np.log(q)))
print("MLE", p, "likelihood", p[0]**3*p[1])''',
'bayesian': '''import numpy as np
heads, tails, alpha, beta = 3, 1, 2, 2
post = np.array([alpha+heads, beta+tails])
print("posterior parameters", post)
print("posterior mean MAP MLE", post[0]/post.sum(), (post[0]-1)/(post.sum()-2), heads/(heads+tails))
print("Gaussian penalty at theta=2 tau=2", 2**2/(2*2**2))''',
'inference': '''import numpy as np
from math import comb
x = np.array([0., 1., 1., 4.])
rng = np.random.default_rng(0)
boot = rng.choice(x, size=(20000, len(x)), replace=True).mean(axis=1)
print("bootstrap percentile CI", np.quantile(boot, [.025, .975]))
print("one-sided p for >=9 of 10", sum(comb(10, k) for k in (9, 10))/2**10)
print("normal CI at 80/100", np.round(.8 + np.array([-1, 1])*1.96*np.sqrt(.8*.2/100), 6))''',
'entropy': '''import numpy as np
p = np.array([.5, .25, .25])
h = -p @ np.log2(p)
print("surprises", -np.log2(p))
print("bits perplexity nats", h, 2**h, h*np.log(2))
print("fair coin entropy", -np.array([.5, .5]) @ np.log2([.5, .5]))''',
'cross_entropy': '''import numpy as np
p, q = np.array([.75, .25]), np.array([.5, .5])
h, ce = -p @ np.log2(p), -p @ np.log2(q)
print("H CE gap bits", np.round([h, ce, ce-h], 6))
print("one-hot nats", -np.array([1., 0.]) @ np.log(q))''',
'kl': '''import numpy as np
p, q = np.array([.75, .25]), np.array([.5, .5])
print("terms bits", np.round(p*np.log2(p/q), 6))
print("forward reverse bits", np.round([p @ np.log2(p/q), q @ np.log2(q/p)], 6))
print("Jensen ratio mean", p @ (q/p))''',
'mutual_information': '''import numpy as np
joint = np.diag([.5, .5])
product = np.outer(joint.sum(axis=1), joint.sum(axis=0))
mask = joint > 0
mi = np.sum(joint[mask]*np.log2(joint[mask]/product[mask]))
print("MI bits", mi, "independent joint", product.tolist())''',
'max_entropy': '''import numpy as np
z = np.log(np.array([2., 1., 1.])) + 1000
shifted = z - z.max()
logp = shifted - np.log(np.exp(shifted).sum())
p = np.exp(logp)
print("softmax", np.round(p, 6))
print("objective logZ", np.round(p @ (z-1000) - p @ logp, 6))
print("target gradient", np.round(p - np.array([1., 0., 0.]), 6))''',
'markov': '''import numpy as np
P = np.array([[.75, .25], [.5, .5]])
pi = np.array([2/3, 1/3])
print("one step", np.array([1., 0.]) @ P)
print("stationarity residual", np.round(pi @ P - pi, 12))
print("A B A probability", pi[0]*P[0, 1]*P[1, 0])''',
'calibration': '''import numpy as np
confidence = np.array([.6, .6, .6, .6, .9, .9, .9, .9])
correct = np.array([1, 1, 0, 0, 1, 1, 1, 0])
gaps = [abs(correct[confidence == c].mean()-c) for c in (.6, .9)]
print("bin accuracies", [correct[confidence == c].mean() for c in (.6, .9)])
print("ECE", np.round(np.mean(gaps), 6))
print("Brier", np.round(np.mean((confidence-correct)**2), 6))''',
'monte_carlo': '''import numpy as np
u = np.array([.1, .3, .7, .9])
f = u*u
paired = (u*u + (1-u)**2)/2
controlled = f - (u-.5)
print("raw paired controlled means", f.mean(), paired.mean(), controlled.mean())
print("population variances", 4/45, 1/180, 1/180)
print("baseline gradients", np.array([-.5, .5])*np.array([0., 1.]), np.array([-.5, .5])*np.array([-.5, .5]))''',
'experiments': '''import numpy as np
A, B = np.array([70., 72., 68., 74.]), np.array([72., 73., 71., 74.])
d = B-A
print("paired differences", d)
print("effect SD SE", d.mean(), d.std(ddof=1), d.std(ddof=1)/np.sqrt(len(d)))
print("20 independent false alarms", 1-.95**20)
print("Bonferroni threshold", .05/20)''',
}

def run_item(name: str) -> tuple[str, dict]:
    """Execute the actual book snippet, returning its stdout and namespace."""
    namespace = {"__name__": "__math4_example__"}
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream), np.printoptions(precision=6, suppress=True):
        exec(compile(SNIPPETS[name], f"math4:{name}", "exec"), namespace)
    return stream.getvalue(), namespace


def clt_experiment(seed=0, repetitions=20000):
    """Independent Bernoulli means and a deliberately dependent control."""
    rng = np.random.default_rng(seed)
    rows, samples = [], {}
    for n in (1, 4, 16, 64, 256, 1024):
        means = rng.binomial(n, .2, size=repetitions) / n
        sd = means.std(ddof=1)
        rows.append({"n": n, "sd": float(sd), "theory": float(.4/np.sqrt(n)),
                     "scaled_sd": float(sd*np.sqrt(n)),
                     "coverage": float(np.mean(np.abs(means-.2) <= 1.96*.4/np.sqrt(n)))})
        samples[n] = (means-.2)/(.4/np.sqrt(n))
    slope = float(np.polyfit(np.log([r['n'] for r in rows]), np.log([r['sd'] for r in rows]), 1)[0])
    shared = rng.binomial(1, .2, size=repetitions)
    return {"seed": seed, "repetitions": repetitions, "rows": rows, "slope": slope,
            "shared_control_sd": float(shared.std(ddof=1))}, samples


def figures(directory: Path, seed=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    result, samples = clt_experiment(seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    z = np.linspace(-4, 4, 300)
    # Half-integer count boundaries avoid aliasing a discrete binomial lattice.
    bins = (np.arange(25.5, 78.5) - 256*.2) / np.sqrt(256*.2*.8)
    axes[0].hist(samples[256], bins=bins, density=True, alpha=.65, label='Bernoulli means, n=256')
    axes[0].plot(z, np.exp(-z*z/2)/np.sqrt(2*np.pi), label='N(0,1) density')
    axes[0].set(xlabel='Standardized mean', ylabel='Density'); axes[0].legend()
    ns = np.array([r['n'] for r in result['rows']])
    axes[1].loglog(ns, [r['sd'] for r in result['rows']], 'o-', label='Measured SD of means')
    axes[1].loglog(ns, .4/np.sqrt(ns), '--', label='0.4 / sqrt(n)')
    axes[1].axhline(result['shared_control_sd'], color='gray', label='Shared-bit control')
    axes[1].set(xlabel='Observations per mean n', ylabel='Standard deviation'); axes[1].legend()
    fig.savefig(directory/'math4_clt.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    ax.plot([.6, .9], [.5, .75], 'o-', label='Two bins, four predictions each')
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted confidence', ylabel='Observed accuracy')
    ax.legend(); fig.savefig(directory/'math4_calibration.png', dpi=160); plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--item', choices=['all', *SNIPPETS], default='all')
    parser.add_argument('--experiment', action='store_true')
    parser.add_argument('--figures', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save', action='store_true', help='Also save stdout/experiment under work/day0/math4')
    args = parser.parse_args()
    outdir = ROOT/'work/day0/math4'
    if args.experiment or args.figures:
        result = figures(ROOT/'tutorial/figures/math', args.seed) if args.figures else clt_experiment(args.seed)[0]
        output = json.dumps(result, indent=2) + '\n'
        filename = f'clt_seed{args.seed}.json'
    else:
        names = SNIPPETS if args.item == 'all' else [args.item]
        output = ''.join(f'[{name}]\n{run_item(name)[0]}' for name in names)
        filename = f'{args.item}.txt'
    print(output, end='')
    if args.save:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir/filename).write_text(output)

if __name__ == '__main__':
    main()
