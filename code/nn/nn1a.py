"""One threshold prediction and one mistake update. CPU, standard library, no writes."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import math


def finite(values):
    if not all(math.isfinite(v) for v in values):
        raise ValueError('values must be finite')


def score(x, weights, bias):
    if not x or len(x) != len(weights):
        raise ValueError('inputs and weights need the same nonzero length')
    finite((*x, *weights, bias))
    result = sum(a * w for a, w in zip(x, weights)) + bias
    finite((result,))
    return result


def predict(value):
    finite((value,))
    return int(value >= 0)  # Equality belongs to class 1.


def signed_label(target):
    if target not in (0, 1):
        raise ValueError('target must use 0/1 encoding')
    return 2 * int(target) - 1


@dataclass(frozen=True)
class Step:
    before: float
    prediction: int
    mistake: int
    label: int
    weights: tuple
    bias: float
    after: float
    after_prediction: int


def update(x, weights, bias, target, eta=0.5):
    label = signed_label(target)
    finite((eta,))
    if eta <= 0:
        raise ValueError('eta must be positive')
    before = score(x, weights, bias)
    prediction = predict(before)
    mistake = int(prediction != target)
    new_weights = tuple(w + mistake * eta * label * a for w, a in zip(weights, x))
    new_bias = bias + mistake * eta * label
    after = score(x, new_weights, new_bias)
    return Step(before, prediction, mistake, label, new_weights, new_bias, after, predict(after))


def show_step(x, weights, bias, target, eta=0.5):
    step = update(x, weights, bias, target, eta)
    print(f'before score={step.before:g} prediction={step.prediction} target={target} mistake={step.mistake}')
    print(f'label={step.label:+d} weights=' + ','.join(f'{w:g}' for w in step.weights) + f' bias={step.bias:g}')
    print(f'after score={step.after:g} prediction={step.after_prediction} mistake={int(step.after_prediction != target)}')


def example(unit):
    if unit == 'roles':
        print(f'input=3 weight=2 contribution={3*2}')
        print(f'changed input=4 same weight=2 contribution={4*2}')
    elif unit == 'contribution':
        for a, w in ((3, 2), (0, 2), (3, -2), (-3, -2), (3, 0)):
            print(f'{w} * {a} = {w*a}')
    elif unit == 'sum':
        print(f'contributions={2*3},{-1*2} total={score((3,2),(2,-1),0):g}')
        print(f'changed contributions={2*1},{-1*6} total={score((1,6),(2,-1),0):g}')
    elif unit == 'bias':
        for a in (0, 2, 3):
            print(f'input={a} score={score((a,), (2,), -3):g}')
        print(f'changed bias=-1 input=2 score={score((2,),(2,),-1):g}')
    elif unit == 'threshold':
        for value in (-2, 0, 2):
            print(f'score={value} prediction={predict(value)}')
    elif unit == 'mistake':
        for value, target in ((-2, 1), (2, 1), (0, 0), (0, 1)):
            print(f'score={value} prediction={predict(value)} target={target} loss={int(predict(value)!=target)}')
    elif unit == 'encoding':
        for target in (0, 1):
            print(f'target={target} signed label={signed_label(target):+d}')
    elif unit == 'positive':
        show_step((2, 1), (0, 0), -2, 1)
    elif unit == 'negative':
        show_step((2, 1), (1, 0), 0, 0)
    elif unit == 'boundary':
        show_step((0, 0), (2, -1), 0, 0)
        show_step((2, 1), (1, 0), 0, 1)
        show_step((1,), (0,), -5, 1)
    elif unit == 'limits':
        step = update((1,), (0,), -0.5, 1)
        for a, target in ((1, 1), (0, 0)):
            old = predict(score((a,), (0,), -0.5))
            new = predict(score((a,), step.weights, step.bias))
            print(f'input={a} target={target} before={old} after={new}')
    else:
        raise ValueError(unit)


UNITS = ('roles', 'contribution', 'sum', 'bias', 'threshold', 'mistake', 'encoding', 'positive', 'negative', 'boundary', 'limits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', choices=(*UNITS, 'all'), default='all')
    args = parser.parse_args()
    for unit in UNITS if args.unit == 'all' else (args.unit,):
        example(unit)


if __name__ == '__main__':
    main()
