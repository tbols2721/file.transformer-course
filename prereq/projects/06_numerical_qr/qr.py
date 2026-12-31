"""Pedagogical real float64 QR. NumPy supplies arrays, not the QR algorithm."""

import math
import numpy as np


def checked_array(value, ndim, name):
    """Require the declared representation; make an owned logical copy."""
    if type(value) is not np.ndarray or value.dtype != np.dtype(np.float64):
        raise ValueError(f"{name} must be a base float64 ndarray (no subclasses)")
    if value.ndim != ndim or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have {ndim} nonempty axes")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value.copy()


def finite(value, name):
    if not np.isfinite(value).all():
        raise ValueError(f"nonfinite {name}")
    return value


def scaled_norm(value):
    """Euclidean/Frobenius norm: scale before squaring; reject overflow."""
    if type(value) is not np.ndarray or value.dtype != np.dtype(np.float64):
        raise ValueError("norm input must be a base float64 ndarray (no subclasses)")
    finite(value, "norm input")
    scale = float(np.max(np.abs(value))) if value.size else 0.0
    if scale == 0.0:
        return 0.0
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            unit = value / scale
            result = scale * math.sqrt(float(np.sum(unit * unit)))
        except FloatingPointError as error:
            raise ValueError("norm arithmetic exceeds float64 range") from error
    if not math.isfinite(result):
        raise ValueError("norm exceeds float64 range")
    return result


def householder_qr(a):
    """Thin QR for nonempty real m-by-n A, including wide/dependent A.

    k=min(m,n); Q is m-by-k and R is k-by-n. The QR itself makes no rank
    decision. Inputs are unchanged. A global scale protects update arithmetic;
    nonfinite intermediates/results are rejected, while underflow is allowed.
    """
    work = checked_array(a, 2, "A")
    m, n = work.shape
    scale = float(np.max(np.abs(work)))
    if scale == 0.0:
        return np.eye(m, min(m, n), dtype=np.float64), np.zeros((min(m, n), n))
    work /= scale
    q = np.eye(m, dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for j in range(min(m, n)):
                x = work[j:, j].copy()
                local_scale = float(np.max(np.abs(x)))
                if local_scale == 0.0:
                    continue
                # Form v on a local scaled vector; the plus sign avoids
                # subtracting nearly equal numbers when x is near e_1.
                v = x / local_scale
                alpha = -math.copysign(scaled_norm(v), float(v[0]))
                v[0] -= alpha
                v /= scaled_norm(v)
                work[j:, j:] -= 2.0 * np.outer(v, v @ work[j:, j:])
                q[:, j:] -= 2.0 * np.outer(q[:, j:] @ v, v)
                work[j, j] = alpha * local_scale
                work[j + 1:, j] = 0.0
            r = work[:min(m, n), :] * scale
    except FloatingPointError as error:
        raise ValueError("QR arithmetic exceeds float64 range") from error
    return finite(q[:, :min(m, n)].copy(), "Q"), finite(r.copy(), "R")


def gram_schmidt(a, modified=False):
    """One-pass classical or modified GS; tall/square, nonzero pivots only.

    This comparison deliberately omits reorthogonalization and pivoting.
    A tiny nonzero norm is accepted; acceptance does not establish rank.
    """
    work = checked_array(a, 2, "A")
    m, n = work.shape
    if m < n:
        raise ValueError("GS comparison requires m >= n")
    scale = float(np.max(np.abs(work)))
    if scale == 0.0:
        raise ValueError("GS zero-column breakdown")
    work /= scale
    q, r = np.zeros_like(work), np.zeros((n, n), dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for j in range(n):
                v = work[:, j].copy()
                if modified:
                    for i in range(j):
                        r[i, j] = q[:, i] @ v
                        v -= r[i, j] * q[:, i]
                else:
                    r[:j, j] = q[:, :j].T @ work[:, j]
                    v -= q[:, :j] @ r[:j, j]
                r[j, j] = scaled_norm(v)
                if r[j, j] == 0.0:
                    raise ValueError("GS zero-column breakdown")
                q[:, j] = v / r[j, j]
            r *= scale
    except FloatingPointError as error:
        raise ValueError("GS arithmetic exceeds float64 range") from error
    return finite(q, "Q"), finite(r, "R")


def least_squares(a, b, rank_rtol=None):
    """QR least squares with heuristic diagonal rank rejection, m >= n.

    rank_rtol defaults to max(m,n)*eps. It bounds abs(R_ii)/max(abs(R));
    this is an explicitly scale-sensitive policy, not an SVD rank oracle.
    """
    a = checked_array(a, 2, "A")
    b = checked_array(b, 1, "b")
    m, n = a.shape
    if m < n or b.shape != (m,):
        raise ValueError("least squares requires m >= n and b.shape == (m,)")
    if rank_rtol is None:
        rank_rtol = max(m, n) * np.finfo(np.float64).eps
    if isinstance(rank_rtol, (bool, np.bool_)) or not isinstance(rank_rtol, (int, float, np.integer, np.floating)):
        raise ValueError("rank_rtol must be a real scalar")
    try:
        rank_rtol = float(rank_rtol)
    except (OverflowError, ValueError) as error:
        raise ValueError("rank_rtol must be a representable finite real scalar") from error
    if not math.isfinite(rank_rtol) or not 0 <= rank_rtol < 1:
        raise ValueError("rank_rtol must lie in [0,1)")
    q, r = householder_qr(a)
    rscale = float(np.max(np.abs(r)))
    if rscale == 0.0 or np.any(np.abs(np.diag(r)) / rscale <= rank_rtol):
        raise ValueError("rank policy rejects a zero or small diagonal pivot")
    bscale = float(np.max(np.abs(b)))
    if bscale == 0.0:
        return np.zeros(n, dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            rs = r / rscale
            c = q.T @ (b / bscale)
            x = np.zeros(n, dtype=np.float64)
            for i in range(n - 1, -1, -1):
                x[i] = (c[i] - rs[i, i + 1:] @ x[i + 1:]) / rs[i, i]
            # A conservative range contract: even finite mathematical x may
            # be rejected if this chosen scale ratio overflows.
            ratio = np.float64(bscale) / np.float64(rscale)
            if ratio == 0.0:
                raise ValueError("least-squares scale ratio underflows to zero")
            x *= ratio
    except FloatingPointError as error:
        raise ValueError("least-squares arithmetic exceeds float64 range") from error
    return finite(x, "solution")


def qr_metrics(a, q, r):
    """Scaled diagnostics; zero A uses absolute reconstruction as convention."""
    a, q, r = checked_array(a, 2, "A"), checked_array(q, 2, "Q"), checked_array(r, 2, "R")
    if q.shape != (a.shape[0], min(a.shape)) or r.shape != (min(a.shape), a.shape[1]):
        raise ValueError("incompatible QR shapes")
    scale = float(np.max(np.abs(a)))
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        orth = scaled_norm(q.T @ q - np.eye(q.shape[1]))
        reconstruction = (scaled_norm(a / scale - q @ (r / scale)) / scaled_norm(a / scale)
                          if scale else scaled_norm(q @ r))
    return {"orthogonality_fro": orth, "relative_reconstruction_fro": reconstruction}


def ls_metrics(a, b, x):
    """Relative residual and angular stationarity (0 at an exact zero residual).

    Stationarity = ||A.T r||_2/(||A||_F ||r||_2); r=b-Ax.
    A and r are individually scaled before forming their contraction.
    """
    a, b, x = checked_array(a, 2, "A"), checked_array(b, 1, "b"), checked_array(x, 1, "x")
    if a.shape != (b.size, x.size):
        raise ValueError("incompatible least-squares shapes")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        residual = finite(b - a @ x, "residual")
        rnorm, bnorm = scaled_norm(residual), scaled_norm(b)
        if bnorm == 0.0 and rnorm != 0.0:
            raise ValueError("relative residual undefined for zero b and nonzero residual")
        relative = rnorm / bnorm if bnorm else 0.0
        ascale, rscale = float(np.max(np.abs(a))), float(np.max(np.abs(residual)))
        stationarity = 0.0
        if ascale and rscale:
            aa, rr = a / ascale, residual / rscale
            stationarity = scaled_norm(aa.T @ rr) / (scaled_norm(aa) * scaled_norm(rr))
    return {"relative_residual_2": relative, "normalized_stationarity": stationarity,
            "residual": residual.tolist()}
