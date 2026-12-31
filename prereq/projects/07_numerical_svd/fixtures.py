"""Unexecuted principal INPUT inventory for independent pre-study review.

Construction alone is not the principal study. No decomposition, evidence
writing, or study runner is called by importing this module.
"""
import numpy as np


def principal_cases():
    """Exactly 24 ordered cases; freeze only after independent acceptance."""
    cases = []

    def add(name, a, expected="accepted", **settings):
        cases.append({"name": name, "A": np.array(a, dtype=np.float64),
                      "expected": expected, "settings": settings})

    add("rational_rotation", [[3, 4], [-12 / 5, 9 / 5]])
    add("bidiagonal_hand", [[3, 0, 5], [4, 5, 0], [0, 0, 5]])
    add("tall_axis", [[3, 0], [0, 4], [0, 0]])
    add("wide_axis", [[3, 0, 0], [0, 4, 0]])
    add("single_column", [[3], [4], [0]])
    add("single_row", [[3, 4, 0]])
    add("distinct_diagonal", np.diag([7., 3., 1.]))
    add("repeated_diagonal", np.diag([3., 3., 1.]))
    add("zero_modes", np.diag([5., 0., 0.]))
    add("zero_tall", np.zeros((3, 2)))
    add("zero_wide", np.zeros((2, 3)))
    add("exact_dependent_sparse", [[1, 1], [0, 0], [0, 0]])
    for name, shape in [("moderate_tall", (5, 3)), ("moderate_wide", (3, 5)), ("moderate_square", (4, 4))]:
        a = np.fromfunction(lambda i, j: np.sin((i + 1) * (j + 2)) + np.cos((i + 2) * (j + 1)) / 3,
                            shape, dtype=np.float64)
        add(name, a)
    add("clustered_diagonal", np.diag([1., 1. - 1e-8, .5]))
    p = np.array([[3 / 5, -4 / 5, 0], [4 / 5, 3 / 5, 0], [0, 0, 1]], dtype=np.float64)
    q = np.array([[1, 0, 0], [0, 3 / 5, -4 / 5], [0, 4 / 5, 3 / 5]], dtype=np.float64)
    # Exactly this parenthesization/evaluation order, before source hashing.
    add("rational_conditioned", (p @ np.diag([1., 1e-4, 1e-8])) @ q.T)
    add("weak_diagonal", np.diag([1., 1e-200]))
    add("deliberate_truncation", np.diag([4., 1., .25]), truncate_rtol=.25)
    add("cap_zero", [[1, 1], [0, 1]], expected="raw_nonconverged", max_rotations=0)
    add("zero_rounded_gram", [[1, 0, 0], [0, 1e-200, 1e-200], [0, 0, 1e-200]], expected="raw_nonconverged")
    add("cap_zero_truncated", [[1, 1], [0, 1]], expected="raw_nonconverged", max_rotations=0, truncate_rtol=1.)
    add("global_scaling_loss", np.diag([1e308, 1e-100]), expected="range_rejection")
    add("singular_restoration_overflow", [[np.finfo(np.float64).max, np.finfo(np.float64).max]], expected="range_rejection")
    return cases
