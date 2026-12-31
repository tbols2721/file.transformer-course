"""Day 0 arithmetic checks. CPU only; no optional dependencies."""
import argparse
import math
from fractions import Fraction


def softmax(values):
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('softmax needs a nonempty finite list')
    weights = [math.exp(x - max(values)) for x in values]
    return [x / sum(weights) for x in weights]


def dot(a, b):
    if len(a) != len(b):
        raise ValueError('dot product lengths must match')
    return sum(x * y for x, y in zip(a, b))


def matmul(a, b):
    if not a or not b or not a[0] or not b[0]:
        raise ValueError('matrices must be nonempty')
    if any(len(r) != len(a[0]) for r in a) or any(len(r) != len(b[0]) for r in b):
        raise ValueError('matrices must be rectangular')
    if len(a[0]) != len(b):
        raise ValueError('inner dimensions must match')
    return [[dot(row, column) for column in zip(*b)] for row in a]


def mean_variance(values):
    if not values:
        raise ValueError('need at least one observation')
    mean = sum(values) / len(values)
    return mean, sum((x - mean) ** 2 for x in values) / len(values)


def checks():
    x = [1, 2, 3, 4, 5]
    return {
        'equals': str((2 + 3 == 5, math.isclose(1/3, 0.333, abs_tol=0.001))),
        'subscript': str([10, 20, 30][1]),
        'sum': str(sum([1, 2, 3])),
        'product': str(math.prod([1, 2, 3])),
        'membership': str(2 in {1, 2, 3}),
        'real_vector': str([float(v) for v in [1, 2, 3]]),
        'function': str([(v, 2*v+1) for v in [0, 1, 2]]),
        'argmax': str(max(range(3), key=[1, 2, 3].__getitem__)),
        'absolute': str(abs(-3)),
        'norm': str(math.sqrt(dot([3, 4], [3, 4]))),
        'expectation': str(0 * 0.25 + 4 * 0.75),
        'log_exp': f'e={math.e:.6f}; exp(1)={math.exp(1):.6f}; log(e)={math.log(math.e):.6f}',
        'fractions': str(Fraction(3,8) + Fraction(5,12)),
        'percent': f'points={60-48}; relative={(60-48)/48*100:.1f}%',
        'scale': f'1e-3={1e-3}; 2**10={2**10}; log2(1024)={math.log2(1024)}',
        'slope': f'secant={(13-5)/(4-0)}; local={(3.0001**2-3**2)/0.0001:.6f}',
        'gradient': f'partial_x={2*3}; gradient={[2*3, 2*4]}',
        'dot': str(dot([1,2,3], [4,5,6])),
        'matmul': str(matmul([[1,2],[3,4]], [[5,6],[7,8]])),
        'statistics': f'mean, population variance={mean_variance(x)}; proportion={3/4}; softmax={[round(p,6) for p in softmax([1,2,3])]}',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topic', choices=list(checks()))
    parser.add_argument('--powers', action='store_true')
    args = parser.parse_args()
    if args.powers:
        print('n  2**n  ratio_to_previous')
        for n in range(0, 31, 5):
            print(f'{n:2} {2**n:10} {"-" if n == 0 else str(2**5)}')
    elif args.topic:
        print(checks()[args.topic])
    else:
        for topic, result in checks().items():
            print(f'{topic}: {result}')
        print(f'6ND={6 * 63_000_000 * 2_500_000_000} FLOPs')


if __name__ == '__main__':
    main()
