"""Readable 6–2–1 sigmoid model, summed squared loss and momentum state.

Parameters: W1(6,2) row-major, b1(2,), W2(2,1), b2(1,), exactly 17.
There is no BCE, Adam, hidden-layer tanh model, minibatch or learned loss mask.
"""
import hashlib
import itertools
import json
import math

import numpy as np

PARAMETERS = 17
SWEEPS = 1425
SNAPSHOTS = (0, 1, 25, 100, 500, 1000, 1425)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('nonboolean integer outside declared domain')
    return value


def array(value, shape=None, name='array'):
    if type(value) is not np.ndarray or value.dtype != np.dtype('float64'):
        raise ValueError(name + ' must be a plain float64 ndarray')
    if shape is not None and value.shape != shape:
        raise ValueError(name + ' has incorrect shape')
    if value.size == 0 or not np.isfinite(value).all():
        raise ValueError(name + ' must be nonempty and finite')
    return value


def finite_operation(operation):
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            value = operation()
        array(value)
        return value
    except (FloatingPointError, OverflowError) as error:
        raise ValueError('nonfinite numerical operation') from error


def data():
    x = np.array(list(itertools.product((0., 1.), repeat=6)), dtype=np.float64)
    y = np.all(x == x[:, ::-1], axis=1).astype(np.float64)[:, None]
    return x, y


def data_record(x, y):
    checked_data(x, y)
    return {'x': x.tolist(), 'y': y.tolist(), 'ordering': 'lexicographic binary six-tuples'}


def checked_inputs(x):
    array(x, name='inputs')
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError('inputs require shape (N,6)')
    return x


def checked_data(x, y):
    checked_inputs(x)
    array(y, (len(x), 1), 'targets')
    if not np.logical_or(y == 0., y == 1.).all():
        raise ValueError('targets must be binary float64 values')


def audit_data(x, y):
    checked_data(x, y)
    expected_x, expected_y = data()
    if not np.array_equal(x, expected_x) or not np.array_equal(y, expected_y):
        raise ValueError('principal data must contain all correctly labeled lexicographic vectors exactly once')
    return True


def unpack(theta):
    array(theta, (PARAMETERS,), 'parameters')
    return theta[:12].reshape(6, 2).copy(), theta[12:14].copy(), theta[14:16].reshape(2, 1).copy(), theta[16:].copy()


def pack(w1, b1, w2, b2):
    for value, shape in zip((w1, b1, w2, b2), ((6, 2), (2,), (2, 1), (1,))):
        array(value, shape, 'parameter bank')
    return np.concatenate([value.ravel() for value in (w1, b1, w2, b2)])


def initialize(seed):
    integer(seed)
    return np.random.default_rng(seed).uniform(-.3, .3, size=PARAMETERS).astype(np.float64)


def sigmoid(value):
    array(value)
    output = np.empty_like(value)
    positive = value >= 0
    output[positive] = 1. / (1. + np.exp(-value[positive]))
    exponent = np.exp(value[~positive])
    output[~positive] = exponent / (1. + exponent)
    return output


def forward(theta, x):
    checked_inputs(x)
    w1, b1, w2, b2 = unpack(theta)
    hidden_preactivation = finite_operation(lambda: x @ w1 + b1)
    hidden = sigmoid(hidden_preactivation)
    logits = finite_operation(lambda: hidden @ w2 + b2)
    probabilities = sigmoid(logits)
    return dict(hidden_preactivation=hidden_preactivation, hidden=hidden,
                logits=logits, probabilities=probabilities)


def loss_gradient(theta, x, y):
    """Every case contributes; each shared parameter receives a sum, not a mean."""
    checked_data(x, y)
    values = forward(theta, x)
    _, _, w2, _ = unpack(theta)
    p, h = values['probabilities'], values['hidden']
    error = p - y
    loss = .5 * float(np.sum(error * error))
    dz = error * p * (1. - p)  # squared loss AND output sigmoid derivative
    dw2 = h.T @ dz
    db2 = np.sum(dz, axis=0)
    da = (dz @ w2.T) * h * (1. - h)
    dw1 = x.T @ da
    db1 = np.sum(da, axis=0)
    gradient = pack(dw1, db1, dw2, db2)
    if not math.isfinite(loss):
        raise ValueError('nonfinite loss')
    return dict(loss=loss, gradient=gradient, **values)


def momentum_step(theta, velocity, gradient):
    for name, value in [('parameters', theta), ('velocity', velocity), ('gradient', gradient)]:
        array(value, (PARAMETERS,), name)
    next_velocity = finite_operation(lambda: .9 * velocity - .1 * gradient)
    next_theta = finite_operation(lambda: theta + next_velocity)
    return next_theta, next_velocity


def metrics(probabilities, y):
    array(probabilities, name='probabilities')
    if probabilities.ndim != 2 or probabilities.shape[1] != 1:
        raise ValueError('probabilities require shape (N,1)')
    array(y, probabilities.shape, 'targets')
    if not np.logical_or(y == 0., y == 1.).all() or np.any((probabilities < 0.) | (probabilities > 1.)):
        raise ValueError('binary labels and probabilities in [0,1] required')
    prediction = probabilities >= .5
    positive = y == 1.
    tp = int(np.sum(prediction & positive)); fn = int(np.sum(~prediction & positive))
    tn = int(np.sum(~prediction & ~positive)); fp = int(np.sum(prediction & ~positive))
    count = len(y)
    return dict(count=count, error_count=fp+fn, accuracy=(tp+tn)/count,
                confusion=dict(true_positive=tp, false_negative=fn, true_negative=tn, false_positive=fp),
                positive_recall=tp/(tp+fn) if tp+fn else None,
                negative_recall=tn/(tn+fp) if tn+fp else None,
                predictions=prediction.astype(int).ravel().tolist(), errors=(prediction != positive).ravel().tolist())


def rounded_figure_parameters():
    rows = np.array([[14.2, -3.6, 7.2, -7.2, 3.6, -14.2],
                     [-14.2, 3.6, -7.1, 7.1, -3.6, 14.2]], dtype=np.float64)
    return pack(rows.T.copy(), np.array([-1.1, -1.1]), np.array([[-8.8], [-8.8]]), np.array([6.4]))


class Trainer:
    """A full-domain transition with owned state and atomic in-memory commit."""
    def __init__(self, seed, budget=SWEEPS, parameters=None):
        self._seed, self._budget = integer(seed), integer(budget, 1)
        self._x, self._y = data()
        self._data_sha256 = digest(data_record(self._x, self._y))
        self._theta = initialize(seed) if parameters is None else array(parameters, (PARAMETERS,)).copy()
        self._velocity = np.zeros(PARAMETERS, dtype=np.float64)
        self._sweep = 0

    @property
    def done(self):
        return self._sweep == self._budget

    @property
    def parameters(self):
        return self._theta.copy()

    @property
    def velocity(self):
        return self._velocity.copy()

    def step(self):
        if self.done:
            raise StopIteration('fixed sweep budget complete')
        before = loss_gradient(self._theta, self._x, self._y)
        theta, velocity = momentum_step(self._theta, self._velocity, before['gradient'])
        after = loss_gradient(theta, self._x, self._y)
        row = dict(sweep=self._sweep+1, loss_before=before['loss'], loss_after=after['loss'],
                   gradient_norm_before=float(np.linalg.norm(before['gradient'])),
                   velocity_norm_after=float(np.linalg.norm(velocity)))
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError('nonfinite trace arithmetic')
        self._theta, self._velocity, self._sweep = theta, velocity, row['sweep']
        return row

    def snapshot(self):
        values = loss_gradient(self._theta, self._x, self._y)
        return dict(sweep=self._sweep, parameters=self._theta.tolist(), velocity=self._velocity.tolist(),
                    loss=values['loss'], hidden=values['hidden'].tolist(),
                    probabilities=values['probabilities'].ravel().tolist(),
                    metrics=metrics(values['probabilities'], self._y))

    def state_dict(self):
        return dict(schema='symmetry_momentum_v1', seed=self._seed, budget=self._budget, sweep=self._sweep,
                    data_sha256=self._data_sha256, epsilon=.1, alpha=.9,
                    parameters=self._theta.tolist(), velocity=self._velocity.tolist())

    @classmethod
    def from_state_dict(cls, state):
        keys = {'schema','seed','budget','sweep','data_sha256','epsilon','alpha','parameters','velocity'}
        if type(state) is not dict or set(state) != keys or state['schema'] != 'symmetry_momentum_v1':
            raise ValueError('invalid checkpoint schema')
        seed, budget, sweep = integer(state['seed']), integer(state['budget'], 1), integer(state['sweep'])
        if sweep > budget or type(state['epsilon']) is not float or type(state['alpha']) is not float:
            raise ValueError('invalid checkpoint counter or numerical settings')
        if state['epsilon'] != .1 or state['alpha'] != .9:
            raise ValueError('checkpoint changes frozen optimizer settings')
        for name in ('parameters','velocity'):
            if type(state[name]) is not list or len(state[name]) != PARAMETERS or any(type(v) not in (int,float) for v in state[name]):
                raise ValueError('checkpoint requires 17 finite numeric coordinates')
        result = cls(seed, budget, parameters=np.array(state['parameters'], dtype=np.float64))
        if state['data_sha256'] != result._data_sha256:
            raise ValueError('checkpoint data fingerprint differs')
        result._velocity = array(np.array(state['velocity'],dtype=np.float64), (PARAMETERS,)).copy()
        result._sweep = sweep
        return result


def audit_budget(trace, budget=SWEEPS):
    integer(budget, 1)
    if type(trace) is not list or len(trace) != budget or [row['sweep'] for row in trace] != list(range(1,budget+1)):
        raise ValueError('trace does not match exact frozen sweep budget')
    return True
