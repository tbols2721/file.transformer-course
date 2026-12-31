"""System metrics. No model imports; CPU-only, explicit undefined denominators."""
import math
from collections import Counter


def retrieval_metrics(ranked, relevant, k):
    if k < 1 or not relevant or len(ranked) != len(set(ranked)):
        raise ValueError('positive k, nonempty gold and unique ranked IDs required')
    hits = [int(x in relevant) for x in ranked[:k]]
    recall = sum(hits) / len(relevant)
    rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {'recall': recall, 'rr': rr, 'ndcg': dcg / ideal}


def cohen(a, b):
    if not a or len(a) != len(b):
        raise ValueError('aligned nonempty ratings required')
    n = len(a); ca, cb = Counter(a), Counter(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(ca[c] * cb[c] for c in ca.keys() | cb.keys()) / n**2
    return {'n': n, 'agreement': po, 'chance': pe,
            'kappa': (po - pe) / (1 - pe) if pe < 1 else None}


def fleiss(counts):
    if not counts or len({len(r) for r in counts}) != 1:
        raise ValueError('rectangular item by category count matrix required')
    n = sum(counts[0]); N = len(counts)
    if n < 2 or any(sum(r) != n or any(type(v) is not int or v < 0 for v in r) for r in counts):
        raise ValueError('equal number of >=2 ratings and nonnegative integer counts required')
    ps = [(sum(v*v for v in r) - n) / (n * (n-1)) for r in counts]
    p = [sum(r[j] for r in counts) / (N*n) for j in range(len(counts[0]))]
    po = sum(ps) / N; pe = sum(x*x for x in p)
    return {'agreement': po, 'chance': pe, 'kappa': (po-pe)/(1-pe) if pe < 1 else None}


def pass_at_k(n, c, k):
    if any(type(x) is not int for x in (n,c,k)) or not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError('need integer 0<=c<=n and 1<=k<=n')
    return 1.0 if n-c < k else 1 - math.prod((n-c-i)/(n-i) for i in range(k))


def rate(numerator, denominator):
    if not 0 <= numerator <= denominator:
        raise ValueError('bad counts')
    return numerator / denominator if denominator else None
