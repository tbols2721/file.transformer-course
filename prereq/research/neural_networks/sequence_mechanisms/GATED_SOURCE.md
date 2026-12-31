# Full declared gated-cell source

<span id="gated-code" data-nn14-reading-body="gated-code"></span>

Read the [complete gate derivations and code guide](GATED_GUIDE.md) first. This is a literal full-source display of the actual preserved gated.py (not included in public edition), not a relocated engine or executable lesson block. The Python package and its source-bound imports remain at their historical paths. Its separate first thirty-one finite checks have an accepted saved outcome (not included in public edition); they are not a trained-memory result.

```python-stage
"""Explicit educational float64 LSTM/GRU, saved-forward full BPTT.

No training, loss reduction, dropout, peepholes or import-time execution.
All banks are row-vector banks: W[D,H], U[H,H], b[H].
"""
from dataclasses import dataclass
import math
import numpy as np

MAX_B, MAX_T, MAX_D, MAX_H = 16, 16, 16, 16
MAX_ELEMENTS, MAX_WORK = 4096, 1_000_000
LSTM_GATES = ("f", "i", "o", "g")
GRU_GATES = ("r", "z", "n")
_STAMP = object()


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite intermediate or gradient")
    return value


def _add(a, b):
    return _finite(a + b)


def _mul(a, b):
    return _finite(a * b)


def _sigmoid(q):
    # Exponent is never positive: no exp(+huge) overflow.
    if q >= 0.0:
        return _finite(1.0 / (1.0 + math.exp(-q)))
    e = math.exp(q)
    return _finite(e / (1.0 + e))


def _array(value, dtype, rank, name):
    if type(value) is not np.ndarray or value.dtype != np.dtype(dtype):
        raise TypeError(name + " must be an ndarray of exact " + dtype)
    if value.ndim != rank or any(n <= 0 for n in value.shape):
        raise ValueError(name + " rank or empty axis")
    if value.size > MAX_ELEMENTS:
        raise ValueError(name + " element resource limit")
    if dtype == "float64" and not bool(np.isfinite(value).all()):
        raise ValueError(name + " nonfinite input")
    return value.copy(order="C")


def _shape(a, shape, name):
    if a.shape != shape:
        raise ValueError(name + " shape")


def _forward_inputs(inputs, initial_h, parameters, active, gates):
    x = _array(inputs, "float64", 3, "inputs")
    h = _array(initial_h, "float64", 2, "initial_h")
    mask = _array(active, "bool", 2, "active")
    B, T, D = x.shape
    H = h.shape[1]
    _shape(h, (B, H), "initial_h")
    _shape(mask, (B, T), "active")
    if (B > MAX_B or T > MAX_T or D > MAX_D or H > MAX_H or
            len(gates) * B * T * H * (D + H) > MAX_WORK):
        raise ValueError("gated recurrence resource limit")
    keys = {prefix + gate for gate in gates for prefix in ("W", "U", "b")}
    if type(parameters) is not dict or set(parameters) != keys:
        raise TypeError("parameters must be the exact named bank dictionary")
    owned = {}
    for gate in gates:
        for prefix, shape in (("W", (D, H)), ("U", (H, H)), ("b", (H,))):
            name = prefix + gate
            a = _array(parameters[name], "float64", len(shape), name)
            _shape(a, shape, name)
            owned[name] = a
    return x, h, owned, mask


def _affine(x, h, banks, gate, j):
    value = float(banks["b" + gate][j])
    for d in range(len(x)):
        value = _add(value, _mul(float(x[d]), float(banks["W" + gate][d, j])))
    for k in range(len(h)):
        value = _add(value, _mul(float(h[k]), float(banks["U" + gate][k, j])))
    return value


@dataclass(frozen=True)
class _Cache:
    kind: str
    saved: tuple
    stamp: object


def _cache(kind, pairs):
    return _Cache(kind, tuple((name, a.shape, a.dtype.str, a.tobytes(order="C"))
                             for name, a in pairs), _STAMP)


def _saved(cache, kind):
    if type(cache) is not _Cache or cache.stamp is not _STAMP or cache.kind != kind:
        raise TypeError("foreign cache; use the matching forward return")
    return {name: np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape)
            for name, shape, dtype, raw in cache.saved}


def _seed(value, shape, name):
    if value is None:
        return np.zeros(shape, dtype=np.float64)
    a = _array(value, "float64", len(shape), name)
    _shape(a, shape, name)
    return a


def _grad_banks(old, gates):
    return {prefix + gate: np.zeros_like(old[prefix + gate])
            for gate in gates for prefix in ("W", "U", "b")}


def _affine_reverse(x, recurrent_input, old, bank, gate, dq, dx, dh):
    """Accumulate one affine bank's shared gradients and its two input seeds."""
    D, H = old["W" + gate].shape
    for j in range(H):
        bank["b" + gate][j] = _add(float(bank["b" + gate][j]), dq[j])
        for d in range(D):
            dx[d] = _add(float(dx[d]), _mul(dq[j], float(old["W" + gate][d, j])))
            bank["W" + gate][d, j] = _add(float(bank["W" + gate][d, j]),
                                         _mul(float(x[d]), dq[j]))
        for k in range(H):
            dh[k] = _add(float(dh[k]), _mul(dq[j], float(old["U" + gate][k, j])))
            bank["U" + gate][k, j] = _add(float(bank["U" + gate][k, j]),
                                         _mul(float(recurrent_input[k]), dq[j]))


def lstm_forward(inputs, initial_h, initial_c, parameters, active):
    """Return (h[B,T,H], c[B,T,H], final_h, final_c, opaque cache).

    Modern forget gate, independent f/i/o/g banks, no peepholes. Inactive
    positions freeze BOTH states; all supplied arrays must still be finite.
    """
    x, h0, p, mask = _forward_inputs(inputs, initial_h, parameters, active, LSTM_GATES)
    B, T, D = x.shape
    H = h0.shape[1]
    c0 = _array(initial_c, "float64", 2, "initial_c")
    _shape(c0, (B, H), "initial_c")
    hh = np.empty((B, T + 1, H), dtype=np.float64)
    cc = np.empty_like(hh)
    hh[:, 0, :], cc[:, 0, :] = h0, c0
    values = {gate: np.zeros((B, T, H), dtype=np.float64) for gate in LSTM_GATES}
    for t in range(T):
        for b in range(B):
            if not bool(mask[b, t]):
                hh[b, t + 1, :], cc[b, t + 1, :] = hh[b, t, :], cc[b, t, :]
                continue
            for j in range(H):
                for gate in LSTM_GATES:
                    q = _affine(x[b, t], hh[b, t], p, gate, j)
                    values[gate][b, t, j] = _finite(math.tanh(q)) if gate == "g" else _sigmoid(q)
                f, i, o, g = (float(values[a][b, t, j]) for a in LSTM_GATES)
                cell = _add(_mul(f, float(cc[b, t, j])), _mul(i, g))
                cc[b, t + 1, j] = cell
                hh[b, t + 1, j] = _mul(o, _finite(math.tanh(cell)))
    pairs = [("inputs", x), ("active", mask), ("h_history", hh), ("c_history", cc)]
    pairs.extend(p.items())
    pairs.extend(("gate_" + gate, values[gate]) for gate in LSTM_GATES)
    return (hh[:, 1:, :].copy(), cc[:, 1:, :].copy(), hh[:, -1, :].copy(),
            cc[:, -1, :].copy(), _cache("lstm", pairs))


def lstm_reverse(cache, h_seeds, c_seeds=None, final_h_seed=None, final_c_seed=None):
    """Full saved-forward derivative. Direct h/c and final seeds add, not replace.

    Return inputs, initial_h, initial_c and parameters gradients. No objective
    reduction, loss mask, detach or optimizer is implicit in this API.
    """
    old = _saved(cache, "lstm")
    x, mask, hh, cc = (old[a] for a in ("inputs", "active", "h_history", "c_history"))
    B, T, D = x.shape
    H = hh.shape[2]
    hs = _array(h_seeds, "float64", 3, "h_seeds")
    _shape(hs, (B, T, H), "h_seeds")
    cs = _seed(c_seeds, (B, T, H), "c_seeds")
    future_h = _seed(final_h_seed, (B, H), "final_h_seed")
    future_c = _seed(final_c_seed, (B, H), "final_c_seed")
    dx, bank = np.zeros_like(x), _grad_banks(old, LSTM_GATES)
    for t in range(T - 1, -1, -1):
        prev_h, prev_c = np.zeros((B, H), dtype=np.float64), np.zeros((B, H), dtype=np.float64)
        for b in range(B):
            total_h = [_add(float(hs[b, t, j]), float(future_h[b, j])) for j in range(H)]
            total_c = [_add(float(cs[b, t, j]), float(future_c[b, j])) for j in range(H)]
            if not bool(mask[b, t]):
                prev_h[b, :], prev_c[b, :] = total_h, total_c
                continue
            dq = {gate: [0.0] * H for gate in LSTM_GATES}
            for j in range(H):
                f, i, o, g = (float(old["gate_" + a][b, t, j]) for a in LSTM_GATES)
                v = _finite(math.tanh(float(cc[b, t + 1, j])))
                cell_seed = _add(total_c[j], _mul(_mul(total_h[j], o), _finite(1.0 - v * v)))
                prev_c[b, j] = _mul(cell_seed, f)
                df = _mul(cell_seed, float(cc[b, t, j]))
                di, dg, do = _mul(cell_seed, g), _mul(cell_seed, i), _mul(total_h[j], v)
                dq["f"][j] = _mul(df, _mul(f, 1.0 - f))
                dq["i"][j] = _mul(di, _mul(i, 1.0 - i))
                dq["o"][j] = _mul(do, _mul(o, 1.0 - o))
                dq["g"][j] = _mul(dg, _finite(1.0 - g * g))
            for gate in LSTM_GATES:
                _affine_reverse(x[b, t], hh[b, t], old, bank, gate, dq[gate], dx[b, t], prev_h[b])
        future_h, future_c = prev_h, prev_c
    return {"inputs": dx, "initial_h": future_h, "initial_c": future_c, "parameters": bank}


def gru_forward(inputs, initial_h, parameters, active):
    """Return (states[B,T,H], final[B,H], cache), WRITE-gate reset-before GRU.

    n=tanh(x Wn + (r*hprev) Un + bn); h=(1-z)*hprev+z*n.
    z complements Cho's retain gate. No reset-after variant is implied.
    """
    x, h0, p, mask = _forward_inputs(inputs, initial_h, parameters, active, GRU_GATES)
    B, T, D = x.shape
    H = h0.shape[1]
    hh = np.empty((B, T + 1, H), dtype=np.float64)
    hh[:, 0, :] = h0
    values = {gate: np.zeros((B, T, H), dtype=np.float64) for gate in GRU_GATES}
    uu = np.zeros((B, T, H), dtype=np.float64)
    for t in range(T):
        for b in range(B):
            if not bool(mask[b, t]):
                hh[b, t + 1, :] = hh[b, t, :]
                continue
            for j in range(H):
                for gate in ("r", "z"):
                    values[gate][b, t, j] = _sigmoid(_affine(x[b, t], hh[b, t], p, gate, j))
                uu[b, t, j] = _mul(float(values["r"][b, t, j]), float(hh[b, t, j]))
            for j in range(H):
                n = _finite(math.tanh(_affine(x[b, t], uu[b, t], p, "n", j)))
                values["n"][b, t, j] = n
                z = float(values["z"][b, t, j])
                hh[b, t + 1, j] = _add(_mul(1.0 - z, float(hh[b, t, j])), _mul(z, n))
    pairs = [("inputs", x), ("active", mask), ("h_history", hh), ("reset_input", uu)]
    pairs.extend(p.items())
    pairs.extend(("gate_" + gate, values[gate]) for gate in GRU_GATES)
    return hh[:, 1:, :].copy(), hh[:, -1, :].copy(), _cache("gru", pairs)


def gru_reverse(cache, seeds, final_seed=None):
    """Full BPTT through interpolation, reset multiplication and all affine banks."""
    old = _saved(cache, "gru")
    x, mask, hh, uu = (old[a] for a in ("inputs", "active", "h_history", "reset_input"))
    B, T, D = x.shape
    H = hh.shape[2]
    seeds = _array(seeds, "float64", 3, "seeds")
    _shape(seeds, (B, T, H), "seeds")
    future = _seed(final_seed, (B, H), "final_seed")
    dx, bank = np.zeros_like(x), _grad_banks(old, GRU_GATES)
    for t in range(T - 1, -1, -1):
        previous = np.zeros((B, H), dtype=np.float64)
        for b in range(B):
            total = [_add(float(seeds[b, t, j]), float(future[b, j])) for j in range(H)]
            if not bool(mask[b, t]):
                previous[b, :] = total
                continue
            qn, qz = [0.0] * H, [0.0] * H
            for j in range(H):
                z, n = float(old["gate_z"][b, t, j]), float(old["gate_n"][b, t, j])
                previous[b, j] = _mul(total[j], 1.0 - z)
                qn[j] = _mul(_mul(total[j], z), _finite(1.0 - n * n))
                qz[j] = _mul(_mul(total[j], _finite(n - float(hh[b, t, j]))), _mul(z, 1.0 - z))
            du = np.zeros(H, dtype=np.float64)
            _affine_reverse(x[b, t], uu[b, t], old, bank, "n", qn, dx[b, t], du)
            qr = [0.0] * H
            for k in range(H):
                r = float(old["gate_r"][b, t, k])
                previous[b, k] = _add(float(previous[b, k]), _mul(float(du[k]), r))
                qr[k] = _mul(_mul(float(du[k]), float(hh[b, t, k])), _mul(r, 1.0 - r))
            for gate, dq in (("r", qr), ("z", qz)):
                _affine_reverse(x[b, t], hh[b, t], old, bank, gate, dq, dx[b, t], previous[b])
        future = previous
    return {"inputs": dx, "initial_h": future, "parameters": bank}
```
