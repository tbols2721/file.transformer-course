"""Owned float64 logit vectors with explicit range and underflow diagnostics.

This teaching helper computes no optimizer or statistical confidence bound.
Finite exact logits have full positive support even when stored probabilities
underflow. Exact binary64 target sums are an intentional strict API policy.
"""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np


@dataclass(frozen=True)
class LogitResult:
    centered: np.ndarray
    log_probabilities: np.ndarray
    probabilities: np.ndarray
    centered_log_normalizer: float
    exponential_zero_count: int
    probability_zero_count: int


@dataclass(frozen=True)
class LossResult:
    value: float
    gradient: np.ndarray
    hessian: np.ndarray
    normalization: LogitResult
    finite_minimizer_exists: bool


def _owned_vector(value, name):
    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be an ordinary base ndarray")
    if value.dtype != np.dtype(np.float64) or value.ndim != 1 or value.size < 2:
        raise ValueError(f"{name} must be a float64 vector with at least two entries")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must have finite entries")
    return value.copy()


def stable_logits(logits):
    """Normalize finite ordinary logits; reject nonfinite centered differences.

    Negative exponent/division underflow is permitted and explicitly counted.
    centered_log_normalizer is log(sum exp(centered)), not the original A(z).
    Returned arrays own fresh storage. They may be changed by the caller; a
    frozen dataclass does not make the arrays immutable or certify their rank.
    """
    z = _owned_vector(logits, "logits")
    with np.errstate(over="ignore", invalid="ignore"):
        centered = z - np.max(z)
    if not np.isfinite(centered).all():
        raise ValueError("centered differences exceed the supported float64 range")
    with np.errstate(under="ignore"):
        weights = np.exp(centered)
    try:
        total = math.fsum(float(x) for x in weights)
        log_total = math.log(total)
    except (OverflowError, ValueError) as error:
        raise ValueError("normalization exceeds the supported range") from error
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_probabilities = centered - log_total
        probabilities = weights / total
    if not (math.isfinite(log_total) and np.isfinite(log_probabilities).all()
            and np.isfinite(probabilities).all()):
        raise ValueError("normalized outputs exceed the supported float64 range")
    return LogitResult(centered, log_probabilities, probabilities, log_total,
                       int(np.count_nonzero(weights == 0)),
                       int(np.count_nonzero(probabilities == 0)))


def cross_entropy(logits, target):
    """Compute centered log loss and rounded derivatives for a fixed target.

    The represented target values must sum to one exactly as binary rationals;
    no implicit renormalization or approximate-target reinterpretation occurs.
    The returned attainment flag is an exact support statement for this target,
    not a numerical stationarity claim for these selected logits.
    """
    t = _owned_vector(target, "target")
    if np.any(t < 0):
        raise ValueError("target entries must be nonnegative")
    if sum((Fraction(float(x)) for x in t), Fraction()) != 1:
        raise ValueError("stored target values must sum to one exactly")
    normalized = stable_logits(logits)
    if t.shape != normalized.centered.shape:
        raise ValueError("target and logits must have the same vector shape")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            terms = t * (-normalized.centered)
        value = normalized.centered_log_normalizer + math.fsum(float(x) for x in terms)
    except (OverflowError, ValueError) as error:
        raise ValueError("loss exceeds the supported float64 range") from error
    if not math.isfinite(value) or not np.isfinite(terms).all():
        raise ValueError("loss exceeds the supported float64 range")
    p = normalized.probabilities
    gradient = p - t
    hessian = np.diag(p) - np.outer(p, p)
    if not (np.isfinite(gradient).all() and np.isfinite(hessian).all()):
        raise ValueError("derivatives exceed the supported float64 range")
    return LossResult(value, gradient, hessian, normalized, bool(np.all(t > 0)))
