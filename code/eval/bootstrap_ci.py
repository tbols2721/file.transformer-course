"""Seeded percentile bootstrap, paired differences, Wilson intervals and ECE (CPU)."""
import math
import numpy as np


def bootstrap_ci(values, confidence=0.95, resamples=10000, seed=0):
    """Resample independent item scores; return estimate and percentile bounds."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('finite nonempty vector required')
    if not 0 < confidence < 1 or resamples < 1:
        raise ValueError('invalid bootstrap settings')
    rng = np.random.default_rng(seed)
    # Bound intermediate memory, independent of evaluation size.
    means = np.concatenate([x[rng.integers(len(x), size=(min(256, resamples-i), len(x)))].mean(1)
                            for i in range(0, resamples, 256)])
    alpha = (1-confidence)/2
    lo, hi = np.quantile(means, [alpha, 1-alpha])
    return {'mean': float(x.mean()), 'low': float(lo), 'high': float(hi), 'n': len(x)}


def paired_ci(a, b, **kwargs):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError('paired vectors must have equal shapes')
    return bootstrap_ci(a-b, **kwargs)


def wilson_ci(successes, n, z=1.959963984540054):
    """Default z is the normal 95% quantile; protects intervals at boundaries."""
    if n < 1 or not 0 <= successes <= n:
        raise ValueError('invalid binomial counts')
    p = successes/n; d = 1+z*z/n
    center = (p+z*z/(2*n))/d
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return center-half, center+half


def ece(confidence, correct, bins=10):
    c, y = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    if c.ndim != 1 or c.shape != y.shape or not len(c) or bins < 1:
        raise ValueError('aligned nonempty vectors and positive bins required')
    if not np.isfinite(c).all() or not np.isfinite(y).all() or ((c<0)|(c>1)).any() or ((y<0)|(y>1)).any():
        raise ValueError('probabilities and outcomes must be in [0,1]')
    ids = np.minimum((c*bins).astype(int), bins-1)  # Include confidence exactly 1.
    rows=[]; total=0.0
    for b in range(bins):
        mask=ids==b
        if mask.any():
            acc=float(y[mask].mean()); conf=float(c[mask].mean()); count=int(mask.sum())
            total += count/len(c)*abs(acc-conf)
            rows.append({'bin':b,'n':count,'accuracy':acc,'confidence':conf})
    return {'ece':total,'bins':rows}


if __name__ == '__main__':
    import json
    for n in (100,400,1600):
        x=np.tile([0.,1.],n//2)
        print(json.dumps({'n':n,'accuracy':x.mean(),'se':math.sqrt(0.25/n),
                          'normal_half_width':1.959963984540054*math.sqrt(0.25/n),
                          'bootstrap':bootstrap_ci(x),'wilson':wilson_ci(n//2,n)}))
    print('paired',paired_ci([1,1,0,0],[1,0,1,0]))
