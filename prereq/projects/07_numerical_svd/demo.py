"""Learner hand demonstration; separate from the accepted 96-attempt study."""
from pathlib import Path
import hashlib
from types import ModuleType
import numpy as np

SOURCE_SHA256 = "7a0c730ceafd2d8c1f046f1bc10fd0e17450cd96b26a88ec94e66541959d4fb3"
EXPECTED_STDOUT = """Project 07 hand demo (separate from frozen principal evidence)
pair: t=0.750000 c=0.800000 s=0.600000
pair C: [[0.000000, 5.000000], [-3.000000, 0.000000]]
hand |B|: [[5, 5, 0], [0, 3, 4], [0, 0, 5]]; both accumulators verified
tall thin: U=(3, 2) s=(2,) Vt=(2, 2); scales=[5.000000, 3.000000]
wide thin: U=(2, 2) s=(2,) Vt=(2, 3); scales=[5.000000, 3.000000]
zero full: U=(3, 3) Vt=(2, 2); zero modes=2
truncate .25: raw=[4.000000, 1.000000, 0.250000] returned=[4.000000, 0.000000, 0.000000] dropped=[1, 2]
cap zero: raw_converged=False accepted=False reason=rotation_cap
zero cutoff: smallest returned=0x0.0000000000001p-1022 dropped=[]
range loss: ValueError retained; input unchanged
restoration overflow: ValueError retained; input unchanged
All hand assertions passed; no principal journal written or changed.
"""


def load_svd():
    path = Path(__file__).resolve().with_name("svd.py")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("hand demo requires the reviewed colocated svd.py bytes")
    module = ModuleType("project07_learner_svd")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def assert_close(actual, expected, tolerance=1e-13):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    assert bool(np.all(np.abs(actual - expected) <= tolerance)), (actual, expected)


def fmt(values):
    return "[" + ", ".join(f"{float(x):.6f}" for x in values) + "]"


def build_output():
    svd = load_svd()
    lines = ["Project 07 hand demo (separate from frozen principal evidence)"]
    a, b = np.array([3., -12/5]), np.array([4., 9/5])
    pair = svd.jacobi_rotation(a, b)
    assert_close([pair["t"], pair["c"], pair["s"]], [.75, .8, .6])
    c = np.column_stack((pair["a"], pair["b"]))
    assert_close(c, [[0., 5.], [-3., 0.]])
    lines.append(f"pair: t={pair['t']:.6f} c={pair['c']:.6f} s={pair['s']:.6f}")
    # Values are rounded only for presentation AFTER unrounded assertions.
    lines.append("pair C: [[0.000000, 5.000000], [-3.000000, 0.000000]]")
    hand = np.array([[3., 0., 5.], [4., 5., 0.], [0., 0., 5.]])
    reduced = svd.bidiagonalize(hand)
    assert_close(np.abs(reduced["B"]), [[5., 5., 0.], [0., 3., 4.], [0., 0., 5.]])
    assert_close(reduced["U_left"] @ reduced["B"] @ reduced["V_right"].T, hand)
    assert_close(reduced["U_left"].T @ reduced["U_left"], np.eye(3))
    assert_close(reduced["V_right"].T @ reduced["V_right"], np.eye(3))
    lines.append("hand |B|: [[5, 5, 0], [0, 3, 4], [0, 0, 5]]; both accumulators verified")
    tall = np.array([[3., 4.], [-12/5, 9/5], [0., 0.]])
    for name, matrix in [("tall", tall), ("wide", tall.T)]:
        result = svd.svd(matrix)
        assert result["accepted"] and result["raw_jacobi_converged"]
        assert_close(result["singular_values"], [5., 3.])
        assert_close((result["U"] * result["singular_values"]) @ result["Vt"], matrix)
        assert_close(result["U"].T @ result["U"], np.eye(2))
        assert_close(result["Vt"] @ result["Vt"].T, np.eye(2))
        lines.append(f"{name} thin: U={result['U'].shape} s={result['singular_values'].shape} Vt={result['Vt'].shape}; scales={fmt(result['singular_values'])}")
    zero = svd.svd(np.zeros((3, 2)), full_matrices=True)
    assert zero["accepted"] and zero["completion"]["success"]
    assert_close(zero["U"].T @ zero["U"], np.eye(3))
    assert_close(zero["Vt"] @ zero["Vt"].T, np.eye(2))
    lines.append(f"zero full: U={zero['U'].shape} Vt={zero['Vt'].shape}; zero modes={len(zero['represented_zero_indices'])}")
    truncated = svd.svd(np.diag([4., 1., .25]), truncate_rtol=.25)
    assert truncated["accepted"] and truncated["discarded_indices"].tolist() == [1, 2]
    assert_close(truncated["raw_scales_sorted"], [4., 1., .25])
    assert_close(truncated["singular_values"], [4., 0., 0.])
    lines.append(f"truncate .25: raw={fmt(truncated['raw_scales_sorted'])} returned={fmt(truncated['singular_values'])} dropped={truncated['discarded_indices'].tolist()}")
    cap = svd.svd(np.array([[1., 1.], [0., 1.]]), max_rotations=0)
    assert not cap["accepted"] and not cap["raw_jacobi_converged"] and cap["jacobi"]["reason"] == "rotation_cap"
    lines.append(f"cap zero: raw_converged={cap['raw_jacobi_converged']} accepted={cap['accepted']} reason={cap['jacobi']['reason']}")
    tiny = float(np.nextafter(0., 1.))
    matrix = np.zeros((5, 2)); matrix[:4, 0] = 1.; matrix[4, 1] = tiny
    preserved = svd.svd_direct(matrix, truncate_rtol=0.)
    assert preserved["accepted"] and preserved["singular_values"][1] == tiny
    assert preserved["discarded_indices"].size == 0
    lines.append(f"zero cutoff: smallest returned={float(preserved['singular_values'][1]).hex()} dropped={preserved['discarded_indices'].tolist()}")
    for name, matrix in [("range loss", np.diag([1e308, 1e-100])),
                         ("restoration overflow", np.array([[np.finfo(np.float64).max, np.finfo(np.float64).max]]))]:
        before = matrix.copy()
        try:
            svd.svd(matrix)
        except ValueError:
            assert np.array_equal(matrix, before)
        else:
            raise AssertionError("expected range rejection missing: " + name)
        lines.append(name + ": ValueError retained; input unchanged")
    lines.append("All hand assertions passed; no principal journal written or changed.")
    output = "\n".join(lines) + "\n"
    assert output == EXPECTED_STDOUT, "exact hand-demo presentation changed"
    return output


if __name__ == "__main__":
    print(build_output(), end="")
