"""DEVELOPMENT numerical SVD primitives; principal-study approval is pending.

NumPy supplies float64 array arithmetic, not a decomposition algorithm. The
conservative scaling contract can reject finite mathematical inputs/results.
"""
import math
import numpy as np


def _array(value, ndim, name):
    if type(value) is not np.ndarray or value.dtype != np.dtype(np.float64):
        raise ValueError(f"{name} requires a base float64 ndarray")
    if value.ndim != ndim or any(d == 0 for d in value.shape):
        raise ValueError(f"{name} requires {ndim} nonempty axes")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value.copy()


def _finite(value, name):
    if not np.isfinite(value).all():
        raise ValueError(f"nonfinite {name}")
    return value


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} is outside the float64 scalar domain") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _cap(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("max_rotations must be a nonnegative integer, excluding bool")
    return int(value)


def _divide_scale(value, scale, name):
    result = _finite(value / scale, name)
    if np.any((value != 0) & (result == 0)):
        raise ValueError(f"range loss during {name}: nonzero component erased")
    return result


def _scaled(a):
    scale = float(np.max(np.abs(a)))
    return (a.copy() if scale == 0 else _divide_scale(a, scale, "global scaling")), scale


def _norm(value):
    """Scale before squaring; no reciprocal of a subnormal norm is formed."""
    _finite(value, "norm input")
    scale = float(np.max(np.abs(value))) if value.size else 0.0
    if scale == 0:
        return 0.0
    unit = _divide_scale(value, scale, "local norm scaling")
    result = scale * math.sqrt(float(np.sum(unit * unit, dtype=np.float64)))
    if not math.isfinite(result) or result == 0:
        raise ValueError("norm restoration exceeds the supported range")
    return result


def _restore(value, scale, name):
    result = _finite(value * scale, name)
    if scale and np.any((value != 0) & (result == 0)):
        raise ValueError(f"range loss during {name}: positive magnitude underflows")
    return result


def _reflector(x):
    """Return unit v and target alpha in x's units; None means identity."""
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        return None, 0.0
    local = _divide_scale(x, scale, "reflector scaling")
    # copysign deliberately distinguishes a stored negative zero.
    alpha = -math.copysign(_norm(local), float(local[0]))
    v = local.copy()
    v[0] -= alpha
    v = _divide_scale(v, _norm(v), "reflector normalization")
    return v, alpha * scale


def _orthogonality(q):
    return _norm(q.T @ q - np.eye(q.shape[1], dtype=np.float64))


def bidiagonalize(a):
    """Owned upper-bidiagonal B = U_left.T @ A @ V_right, for every shape.

    Both full orthogonal accumulators are updated on their right. A wide last
    row can retain its superdiagonal. Range-loss/overflow fail before returning.
    """
    original = _array(a, 2, "A")
    m, n = original.shape
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            work, scale = _scaled(original)
            original_scaled = work.copy()
            left = np.eye(m, dtype=np.float64)
            right = np.eye(n, dtype=np.float64)
            for k in range(min(m, n)):
                v, alpha = _reflector(work[k:, k].copy())
                if v is not None:
                    work[k:, k:] -= 2 * np.outer(v, v @ work[k:, k:])
                    left[:, k:] -= 2 * np.outer(left[:, k:] @ v, v)
                    work[k, k] = alpha
                    work[k + 1:, k] = 0.0
                if k + 1 < n:
                    v, alpha = _reflector(work[k, k + 1:].copy())
                    if v is not None:
                        work[k:, k + 1:] -= 2 * np.outer(work[k:, k + 1:] @ v, v)
                        right[:, k + 1:] -= 2 * np.outer(right[:, k + 1:] @ v, v)
                        work[k, k + 1] = alpha
                        work[k, k + 2:] = 0.0
            _finite(work, "bidiagonal work")
            _finite(left, "left accumulator")
            _finite(right, "right accumulator")
            mask = np.fromfunction(lambda i, j: (j != i) & (j != i + 1), (m, n), dtype=int)
            denominator = _norm(original_scaled)
            residual = _norm(original_scaled - left @ work @ right.T)
            diagnostics = {"structural_fro_scaled": _norm(work[mask]),
                           "relative_reconstruction_fro": residual / denominator if denominator else residual,
                           "left_orthogonality_fro": _orthogonality(left),
                           "right_orthogonality_fro": _orthogonality(right),
                           "global_scaling_erased_components": 0}
            restored = _restore(work, scale, "bidiagonal restoration")
    except FloatingPointError as error:
        raise ValueError("bidiagonal arithmetic/restoration exceeds float64 range") from error
    return {"B": restored.copy(), "B_scaled": work.copy(), "U_left": left.copy(),
            "V_right": right.copy(), "input_scale": scale, "diagnostics": diagnostics}


def jacobi_rotation(a, b):
    """Inspect one signed two-column rotation, using independent old copies."""
    a, b = _array(a, 1, "column a"), _array(b, 1, "column b")
    if a.shape != b.shape:
        raise ValueError("Jacobi columns require identical shapes")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            if scale == 0:
                alpha = beta = gamma = 0.0
            else:
                aa = _divide_scale(a, scale, "Jacobi pair scaling")
                bb = _divide_scale(b, scale, "Jacobi pair scaling")
                alpha, beta, gamma = float(aa @ aa), float(bb @ bb), float(aa @ bb)
            if gamma == 0:
                t = 0.0
            else:
                d = (beta - alpha) / 2
                t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d else 1.0
            c = 1 / math.sqrt(1 + t * t)
            s = t * c
            first, second = _finite(c * a - s * b, "rotated a"), _finite(s * a + c * b, "rotated b")
    except FloatingPointError as error:
        raise ValueError("Jacobi rotation exceeds float64 range") from error
    return {"a": first.copy(), "b": second.copy(), "t": t, "c": c, "s": s,
            "alpha_pair_scaled": alpha, "beta_pair_scaled": beta,
            "gamma_pair_scaled": gamma, "pair_scale": scale}


def _geometry(c):
    n = c.shape[1]
    norms = np.array([_norm(c[:, j]) for j in range(n)], dtype=np.float64)
    unit = np.zeros_like(c)
    for j in range(n):
        if norms[j] > 0:
            unit[:, j] = _divide_scale(c[:, j], float(norms[j]), "column normalization")
    gram = _finite(c.T @ c, "Gram matrix")
    correlations = _finite(unit.T @ unit, "normalized correlations")
    offdiag = gram.copy()
    np.fill_diagonal(offdiag, 0.0)
    offcorr = correlations.copy()
    np.fill_diagonal(offcorr, 0.0)
    pivot, pivot_abs = None, 0.0
    for i in range(n):
        for j in range(i + 1, n):
            magnitude = abs(float(gram[i, j]))
            # Strict comparison preserves the first lexicographic exact tie.
            if pivot is None or magnitude > pivot_abs:
                pivot, pivot_abs = (i, j), magnitude
    return {"norms": norms, "gram": gram, "correlations": correlations,
            "gram_offdiag_fro_scaled": _norm(offdiag),
            "max_normalized_correlation": float(np.max(np.abs(offcorr))),
            "pivot": pivot, "pivot_abs": pivot_abs}


def jacobi_columns(a, *, correlation_tol=1e-12, max_rotations=10000):
    """Raw maximal-Gram-pivot Jacobi, including honest wide nonconvergence.

    All positive represented columns enter the normalized-correlation gate.
    There is no retained-only gate, sorting, rank threshold, or omitted column.
    """
    original = _array(a, 2, "A")
    tolerance, cap = _scalar(correlation_tol, "correlation_tol"), _cap(max_rotations)
    n = original.shape[1]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            c, scale = _scaled(original)
            original_scaled = c.copy()
            v = np.eye(n, dtype=np.float64)
            count, history = 0, []
            geometry = _geometry(c)
            while geometry["max_normalized_correlation"] > tolerance:
                if count == cap:
                    reason = "rotation_cap"
                    break
                if geometry["pivot_abs"] == 0:
                    reason = "zero_rounded_gram_pivot"
                    break
                i, j = geometry["pivot"]
                old_a, old_b = c[:, i].copy(), c[:, j].copy()
                rotation = jacobi_rotation(old_a, old_b)
                if rotation["gamma_pair_scaled"] == 0:
                    reason = "zero_locally_scaled_gram_pivot"
                    break
                before = geometry
                c[:, i], c[:, j] = rotation["a"], rotation["b"]
                old_vi, old_vj = v[:, i].copy(), v[:, j].copy()
                v[:, i] = rotation["c"] * old_vi - rotation["s"] * old_vj
                v[:, j] = rotation["s"] * old_vi + rotation["c"] * old_vj
                count += 1
                geometry = _geometry(c)
                history.append({"rotation": count, "pair": [i, j], "t": rotation["t"],
                                "c": rotation["c"], "s": rotation["s"],
                                "pivot_abs_scaled": before["pivot_abs"],
                                "gram_offdiag_before_scaled": before["gram_offdiag_fro_scaled"],
                                "gram_offdiag_after_scaled": geometry["gram_offdiag_fro_scaled"],
                                "max_correlation_after": geometry["max_normalized_correlation"]})
                if np.array_equal(old_a, c[:, i]) and np.array_equal(old_b, c[:, j]):
                    reason = "unchanged_columns_stagnation"
                    break
            else:
                reason = "zero_matrix" if scale == 0 else "no_pair" if n == 1 else "correlation_tolerance"
            converged = geometry["max_normalized_correlation"] <= tolerance
            denominator = _norm(original_scaled)
            invariant = _norm(c - original_scaled @ v)
            raw_norms = _restore(geometry["norms"], scale, "raw scale restoration")
            restored = _restore(c, scale, "Jacobi column restoration")
            offdiag = geometry["gram_offdiag_fro_scaled"]
            # Original-unit squared-scale diagnostics may exceed float64 even
            # when the factors themselves are representable. Label that case.
            original_offdiag = offdiag * scale * scale
            original_offdiag_available = math.isfinite(original_offdiag) and (offdiag == 0 or original_offdiag != 0)
            diagnostics = {"max_normalized_correlation": geometry["max_normalized_correlation"],
                           "gram_offdiag_fro_scaled": offdiag,
                           "gram_offdiag_fro_original": original_offdiag if original_offdiag_available else None,
                           "original_gram_diagnostic_status": "available" if original_offdiag_available else "outside_float64_range",
                           "relative_invariant_fro": invariant / denominator if denominator else invariant,
                           "right_orthogonality_fro": _orthogonality(v),
                           "global_scaling_erased_components": 0}
    except FloatingPointError as error:
        raise ValueError("Jacobi arithmetic/restoration exceeds float64 range") from error
    return {"C": restored.copy(), "C_scaled": c.copy(), "V": v.copy(),
            "raw_norms": raw_norms.copy(), "raw_norms_scaled": geometry["norms"].copy(),
            "correlations": geometry["correlations"].copy(), "input_scale": scale,
            "rotations": count, "history": history, "converged": bool(converged),
            "reason": reason, "diagnostics": diagnostics}


def _complete_columns(initial, known, desired):
    """Preserve positive-mode directions; complete only explicitly empty slots.

    Two-pass modified Gram–Schmidt on ordered coordinate vectors is a numerical
    completion policy, not a rank test. Positive-mode columns are never changed
    or silently reorthogonalized. Failure leaves zero placeholders and a flag.
    """
    rows, width = initial.shape
    if desired < width or desired > rows or len(known) != width:
        raise ValueError("invalid basis-completion dimensions")
    result = np.zeros((rows, desired), dtype=np.float64)
    result[:, :width] = initial
    basis = [result[:, j].copy() for j in range(width) if known[j]]
    empty = [j for j in range(width) if not known[j]] + list(range(width, desired))
    threshold = 16 * max(rows, desired) * np.finfo(np.float64).eps
    records = []
    for slot in empty:
        filled = False
        for coordinate in range(rows):
            candidate = np.zeros(rows, dtype=np.float64)
            candidate[coordinate] = 1.0
            for _ in range(2):
                for direction in basis:
                    candidate -= float(direction @ candidate) * direction
            norm = _norm(candidate)
            if norm > threshold:
                direction = _divide_scale(candidate, norm, "completion normalization")
                result[:, slot] = direction
                basis.append(direction.copy())
                records.append({"slot": slot, "coordinate": coordinate, "residual_norm": norm})
                filled = True
                break
        if not filled:
            return result, {"success": False, "reason": "basis_completion_exhausted",
                            "threshold": threshold, "records": records, "unfilled_slot": slot}
    return result, {"success": True, "reason": "completed" if empty else "not_needed",
                    "threshold": threshold, "records": records, "unfilled_slot": None}


def _at_relative_cutoff(value, reference, cutoff):
    """Compare positive stored floats exactly, without ratio/product rounding.

    This is a truncation decision only, not a claim about exact input spectra.
    Python integer cross-products cannot underflow at subnormal boundaries.
    """
    value_num, value_den = float(value).as_integer_ratio()
    reference_num, reference_den = float(reference).as_integer_ratio()
    cutoff_num, cutoff_den = float(cutoff).as_integer_ratio()
    return value_num * reference_den * cutoff_den <= reference_num * cutoff_num * value_den


def _svd_recover(a, correlation_tol, max_rotations, recovery_rtol, truncate_rtol, full_matrices, reduced):
    original = _array(a, 2, "A")
    tolerance = _scalar(correlation_tol, "correlation_tol")
    cap = _cap(max_rotations)
    budget = _scalar(recovery_rtol, "recovery_rtol")
    truncation = None if truncate_rtol is None else _scalar(truncate_rtol, "truncate_rtol")
    if type(full_matrices) is not bool:
        raise ValueError("full_matrices must be an actual Python bool")
    m, n = original.shape
    p = min(m, n)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            normalized, scale = _scaled(original)
            if reduced:
                reduction = bidiagonalize(normalized)
                work, left, right = reduction["B"], reduction["U_left"], reduction["V_right"]
            else:
                reduction = None
                work, left, right = normalized.copy(), np.eye(m), np.eye(n)
            wide = m < n
            raw = jacobi_columns(work.T if wide else work, correlation_tol=tolerance, max_rotations=cap)
            # Raw norms here are in A's global scaled units; raw itself retains
            # its additional local matrix scale and all unsorted columns.
            order = np.argsort(-raw["raw_norms"], kind="stable")
            raw_scaled_sorted = raw["raw_norms"][order].copy()
            raw_original = _restore(raw["raw_norms"], scale, "singular scale restoration")
            positive = raw_scaled_sorted > 0
            largest_original = float(raw_original[order[0]])
            dropped = np.array([
                bool(positive[j]) and truncation is not None
                and _at_relative_cutoff(raw_original[order[j]], largest_original, truncation)
                for j in range(p)
            ], dtype=bool)
            retained = positive & ~dropped
            returned_scaled = raw_scaled_sorted.copy()
            returned_scaled[dropped] = 0.0
            returned = _restore(returned_scaled, scale, "returned singular scale restoration")
            ordered_c = raw["C"][:, order].copy()
            directions = np.zeros_like(ordered_c)
            for j in range(p):
                if retained[j]:
                    directions[:, j] = _divide_scale(ordered_c[:, j], float(raw_scaled_sorted[j]), "positive-mode normalization")
            desired = directions.shape[0] if full_matrices else p
            q, completion = _complete_columns(directions, retained.tolist(), desired)
            rotating_factor = raw["V"][:, order].copy()
            if wide:
                # B.T=Q S R.T => B=R S Q.T, then both reduction recoveries.
                u, v = left @ rotating_factor, right @ q
            else:
                u, v = left @ q, right @ rotating_factor
            _finite(u, "recovered U"); _finite(v, "recovered V")
            denominator = _norm(normalized)
            residual = _norm(normalized - (u[:, :p] * returned_scaled) @ v[:, :p].T)
            discarded_scaled = _norm(ordered_c[:, dropped])
            discarded_original = float(_restore(np.array([discarded_scaled]), scale, "discarded-energy restoration")[0])
            omission_relative = discarded_scaled / denominator if denominator else discarded_scaled
            permitted_error = budget + omission_relative
            reconstruction = residual / denominator if denominator else residual
            u_orth, v_orth = _orthogonality(u), _orthogonality(v)
            reduction_error = reduction["diagnostics"]["relative_reconstruction_fro"] if reduction else 0.0
            gates = {"raw_jacobi_converged": raw["converged"],
                     "completion": completion["success"],
                     "reconstruction": reconstruction <= permitted_error,
                     "U_orthogonality": u_orth <= budget,
                     "V_orthogonality": v_orth <= budget,
                     "jacobi_invariant": raw["diagnostics"]["relative_invariant_fro"] <= budget,
                     "reduction_reconstruction": reduction_error <= budget,
                     "finite_factors": True,
                     "shapes": u.shape == (m, m if full_matrices else p) and v.shape == (n, n if full_matrices else p)}
            accepted = all(gates.values())
            failures = [name for name, passed in gates.items() if not passed]
    except FloatingPointError as error:
        raise ValueError("SVD recovery/completion exceeds float64 range") from error
    return {"U": u.copy(), "singular_values": returned.copy(), "Vt": v.T.copy(),
            "accepted": bool(accepted), "raw_jacobi_converged": raw["converged"],
            "reason": "accepted" if accepted else ";".join(failures), "gates": gates,
            "jacobi_orientation": "B.T" if wide and reduced else "B" if reduced else "A.T" if wide else "A",
            "input_scale": scale, "full_matrices": full_matrices,
            "raw_scales": raw_original.copy(), "raw_scales_sorted": raw_original[order].copy(),
            "sort_indices": order.copy(), "retained_indices": order[retained].copy(),
            "represented_zero_indices": order[~positive].copy(),
            "discarded_indices": order[dropped].copy(), "discarded_raw_scales": raw_original[order[dropped]].copy(),
            "discarded_columns_scaled": ordered_c[:, dropped].copy(),
            "discarded_columns_fro": discarded_original, "discarded_columns_fro_scaled": discarded_scaled,
            "truncate_rtol": truncation, "truncation_reference_raw_scale": float(raw_original[order[0]]),
            "truncation_equality_rule": "exact stored original-unit raw scale <= largest raw scale * truncate_rtol",
            "diagnostics": {"relative_reconstruction_fro": reconstruction,
                            "permitted_reconstruction_error": permitted_error,
                            "discarded_relative_fro": omission_relative,
                            "U_orthogonality_fro": u_orth, "V_orthogonality_fro": v_orth,
                            "reduction_reconstruction_fro": reduction_error},
            "completion": completion, "jacobi": raw, "reduction": reduction}


def svd(a, *, correlation_tol=1e-12, max_rotations=10000, recovery_rtol=1e-10,
        truncate_rtol=None, full_matrices=False):
    """Candidate SVD through upper bidiagonalization and oriented Jacobi.

    Wide inputs use B.T and swap recovery factors. Positive raw modes are never
    dropped by default. Optional truncation explicitly returns an approximation
    with its discarded scales/energy; unresolved raw Jacobi still means
    accepted=False. Numeric rejection raises ValueError, leaving input intact.
    """
    return _svd_recover(a, correlation_tol, max_rotations, recovery_rtol, truncate_rtol, full_matrices, True)


def svd_direct(a, *, correlation_tol=1e-12, max_rotations=10000, recovery_rtol=1e-10,
               truncate_rtol=None, full_matrices=False):
    """Direct A/A.T Jacobi algorithm control, sharing the rotation primitive."""
    return _svd_recover(a, correlation_tol, max_rotations, recovery_rtol, truncate_rtol, full_matrices, False)
