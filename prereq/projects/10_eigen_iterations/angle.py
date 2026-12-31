"""Observed stable one-line coordinate angle; no primary/QR/provider work."""
import math


def _stable_line_angle(coordinates, target_indices):
    """Return(angle, reason) under the caller's analytic orthonormal-basis premise.

    Rounded coordinates are observations. Returned zero is never an exact
    original-vector target-membership certificate. No acos overlap subtraction.
    """
    z = [complex(v) for v in coordinates]
    if not 1 <= len(z) <= 32:
        return None, "coordinate dimension outside1..32"
    if any(type(j) is not int or not 0 <= j < len(z) for j in target_indices) or len(set(target_indices)) != len(target_indices):
        return None, "invalid target indices"
    if len(target_indices) != 1:
        return None, "target is not one declared line"
    components = [(v.real, v.imag) for v in z]
    if any(not math.isfinite(v) for pair in components for v in pair):
        return None, "coordinate is nonfinite"
    scale = max(abs(v) for pair in components for v in pair)
    if scale == 0.0:
        return None, "coordinate vector is zero"
    scaled = [(a / scale, b / scale) for a, b in components]
    if any(v != 0.0 and s == 0.0 for pair, small in zip(components, scaled) for v, s in zip(pair, small)):
        return None, "coordinate scaling underflow"
    target = target_indices[0]
    target_norm = math.hypot(*scaled[target])
    outside_norm = math.hypot(*(v for j, pair in enumerate(scaled) if j != target for v in pair))
    return math.atan2(outside_norm, target_norm), None
