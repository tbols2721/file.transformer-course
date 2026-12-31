"""CPU statistics for paired research claims. No benchmark scores are invented."""
from __future__ import annotations
import itertools
import math
import numpy as np
from scipy.stats import binomtest, beta


def vector(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('need a nonempty finite vector')
    return x


def sign_test(d):
    d = vector(d)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    return dict(wins=wins, losses=losses, ties=int((d == 0).sum()),
                p=float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.)


def mcnemar(a, b):
    a, b = vector(a), vector(b)
    if a.shape != b.shape or not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError('aligned binary outcomes required')
    result = sign_test(b-a)
    result.update(b_only=int(((a == 0) & (b == 1)).sum()),
                  a_only=int(((a == 1) & (b == 0)).sum()), delta=float((b-a).mean()))
    return result


def adjust(p):
    p = vector(p)
    if ((p < 0) | (p > 1)).any():
        raise ValueError('p values must be in [0,1]')
    m = len(p); order = np.argsort(p); ranked = p[order]
    holm = np.maximum.accumulate(ranked * np.arange(m, 0, -1))
    bh = np.minimum.accumulate((ranked*m/np.arange(1, m+1))[::-1])[::-1]
    h, b = np.empty(m), np.empty(m)
    h[order], b[order] = np.minimum(holm, 1), np.minimum(bh, 1)
    return dict(bonferroni=np.minimum(p*m, 1).tolist(), holm=h.tolist(), bh=b.tolist())


def factorial(loss):
    """loss is (independent seeds, warmup level, smoothing level). Positive = worse."""
    a = np.asarray(loss, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (2, 2) or not len(a) or not np.isfinite(a).all():
        raise ValueError('need finite (seeds,2,2) losses')
    return dict(warmup=(a[:, 1, :]-a[:, 0, :]).mean(1),
                smoothing=(a[:, :, 1]-a[:, :, 0]).mean(1),
                interaction=a[:, 1, 1]-a[:, 1, 0]-a[:, 0, 1]+a[:, 0, 0])


def paired_bootstrap(a, b, seed=0, resamples=10000):
    a, b = vector(a), vector(b)
    if a.shape != b.shape or resamples < 1:
        raise ValueError('aligned pairs and positive resamples required')
    d = b-a
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(len(d), size=(min(256, resamples-i), len(d)))].mean(1)
                            for i in range(0, resamples, 256)])
    lo, hi = np.quantile(means, [.025, .975])
    return dict(mean=float(d.mean()), low=float(lo), high=float(hi))


def beta_win(d):
    """Uniform prior on sign probability, conditional on nonzero contrast."""
    s = sign_test(d); a, b = 1+s['wins'], 1+s['losses']
    lo, hi = beta.ppf([.025, .975], a, b)
    return dict(a=a, b=b, mean=a/(a+b), low=float(lo), high=float(hi),
                probability_above_half=float(beta.sf(.5, a, b)))
