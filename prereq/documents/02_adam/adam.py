"""Owned, atomic float64 implementation of Kingma/Ba Algorithm 1.

This is the corrected-moment form with sqrt(vhat) + epsilon in the denominator.
No weight decay, AMSGrad, schedule, clipping, or external framework is involved.
"""

import math

import numpy as np


MAX_STEP = 2 ** 53 - 1
SCHEMA = "adam_algorithm1_v1"
STATE_KEYS = {"schema", "theta", "m", "v", "t", "alpha", "beta1", "beta2", "epsilon"}


def number(value):
    if type(value) not in (int, float):
        raise ValueError("expected a finite nonboolean Python number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError("number cannot be represented") from error
    if not math.isfinite(value):
        raise ValueError("number must be finite")
    return value


def vector(value, shape=None):
    if (type(value) is not np.ndarray or value.dtype != np.dtype("float64")
            or value.ndim != 1 or value.size == 0):
        raise ValueError("expected a nonempty rank-one plain float64 ndarray")
    if shape is not None and value.shape != shape:
        raise ValueError("array shape must match the parameter vector exactly")
    if not np.isfinite(value).all():
        raise ValueError("array values must be finite")
    result = value.copy()
    result.flags.writeable = False
    return result


def _state_vector(value):
    if type(value) is not list or not value:
        raise ValueError("state arrays must be nonempty lists of numbers")
    return np.array([number(item) for item in value], dtype=np.float64)


class Adam:
    """Keep owned parameters and all state needed for the next deterministic step."""

    def __init__(self, parameters, alpha=.001, beta1=.9, beta2=.999, epsilon=1e-8):
        self._theta = vector(parameters)
        self._alpha, self._beta1, self._beta2, self._epsilon = map(number, (alpha, beta1, beta2, epsilon))
        if self._alpha <= 0 or self._epsilon <= 0 or not (0 <= self._beta1 < 1 and 0 <= self._beta2 < 1):
            raise ValueError("require alpha>0, epsilon>0 and beta1,beta2 in [0,1)")
        self._m = vector(np.zeros_like(self._theta))
        self._v = vector(np.zeros_like(self._theta))
        self._t = 0

    @property
    def parameters(self):
        return self._theta.copy()

    def step(self, gradient):
        gradient = vector(gradient, self._theta.shape)
        if self._t >= MAX_STEP:
            raise ValueError("maximum supported update count reached")
        t = self._t + 1
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                m = self._beta1 * self._m + (1 - self._beta1) * gradient
                v = self._beta2 * self._v + (1 - self._beta2) * (gradient * gradient)
                mhat = m / (1 - self._beta1 ** t)
                vhat = v / (1 - self._beta2 ** t)
                update = self._alpha * mhat / (np.sqrt(vhat) + self._epsilon)
                theta = self._theta - update
                checked = {name: vector(value, self._theta.shape) for name, value in (
                    ("m", m), ("v", v), ("mhat", mhat), ("vhat", vhat), ("update", update), ("theta", theta))}
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("nonfinite Adam step arithmetic") from error
        # Commit only after every computation and shape/finite check succeeds.
        self._theta, self._m, self._v, self._t = checked["theta"], checked["m"], checked["v"], t
        return {"t": t, **{name: value.copy() for name, value in checked.items()}}

    def state_dict(self):
        return {"schema": SCHEMA, "theta": self._theta.tolist(), "m": self._m.tolist(),
                "v": self._v.tolist(), "t": self._t, "alpha": self._alpha,
                "beta1": self._beta1, "beta2": self._beta2, "epsilon": self._epsilon}

    @classmethod
    def from_state_dict(cls, state):
        if type(state) is not dict or set(state) != STATE_KEYS or state["schema"] != SCHEMA:
            raise ValueError("invalid Adam state schema or fields")
        t = state["t"]
        if type(t) is not int or not 0 <= t <= MAX_STEP:
            raise ValueError("state t must be a supported nonnegative integer")
        result = cls(_state_vector(state["theta"]), **{key: state[key] for key in ("alpha", "beta1", "beta2", "epsilon")})
        m = vector(_state_vector(state["m"]), result._theta.shape)
        v = vector(_state_vector(state["v"]), result._theta.shape)
        if (v < 0).any() or (t == 0 and ((m != 0).any() or (v != 0).any())):
            raise ValueError("second moment must be nonnegative; time-zero moments must be zero")
        result._m, result._v, result._t = m, v, t
        return result
