"""DEVELOPMENT unit/hand checks, not an approved principal numerical study."""
import importlib.util
import math
from pathlib import Path
import unittest
from fractions import Fraction
import numpy as np

_SPEC = importlib.util.spec_from_file_location("project07_svd_development", Path(__file__).with_name("svd.py"))
svd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(svd)


class DevelopmentPrimitives(unittest.TestCase):
    def assertClose(self, actual, expected, atol=1e-13):
        self.assertEqual(np.shape(actual), np.shape(expected))
        self.assertTrue(np.all(np.abs(np.asarray(actual) - expected) <= atol), (actual, expected))

    def test_bidiagonal_hand_magnitudes_and_both_accumulators(self):
        a = np.array([[3., 0., 5.], [4., 5., 0.], [0., 0., 5.]])
        result = svd.bidiagonalize(a)
        # Sign-sensitive exact-zero path remains an explicitly reported draft
        # gate, not a silently changed expected signed fixture.
        self.assertClose(np.abs(result["B"]), [[5., 5., 0.], [0., 3., 4.], [0., 0., 5.]])
        self.assertClose(result["U_left"] @ result["B"] @ result["V_right"].T, a)
        self.assertGreater(svd._norm(a - result["B"] @ result["V_right"].T), 1)
        self.assertGreater(svd._norm(a - result["U_left"] @ result["B"]), 1)
        self.assertEqual(result["diagnostics"]["structural_fro_scaled"], 0)

    def test_exact_zero_leading_sign_and_identity(self):
        v, alpha = svd._reflector(np.array([0., -3.]))
        self.assertEqual(alpha, -3)
        self.assertClose((np.eye(2) - 2 * np.outer(v, v)) @ np.array([0., -3.]), [-3., 0.])
        v, alpha = svd._reflector(np.array([-0., -3.]))
        self.assertEqual(alpha, 3)
        self.assertEqual(svd._reflector(np.zeros(2)), (None, 0.0))

    def test_exact_rational_signed_bidiagonal_route(self):
        f = Fraction
        def mm(a, b):
            return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
        a = [[f(3), f(0), f(5)], [f(4), f(5), f(0)], [f(0), f(0), f(5)]]
        h1 = [[f(-3, 5), f(-4, 5), f(0)], [f(-4, 5), f(3, 5), f(0)], [f(0), f(0), f(1)]]
        k1 = [[f(1), f(0), f(0)], [f(0), f(-4, 5), f(-3, 5)], [f(0), f(-3, 5), f(4, 5)]]
        h2 = [[f(1), f(0), f(0)], [f(0), f(0), f(1)], [f(0), f(1), f(0)]]
        k2 = h3 = [[f(1), f(0), f(0)], [f(0), f(1), f(0)], [f(0), f(0), f(-1)]]
        before_h2 = mm(mm(h1, a), k1)
        self.assertEqual(before_h2[1][1], 0)  # the exact sign-sensitive branch
        b = mm(mm(mm(h3, h2), mm(h1, a)), mm(k1, k2))
        self.assertEqual(b, [[-5, 5, 0], [0, -3, -4], [0, 0, -5]])

    def test_tall_wide_upper_structure(self):
        for a in [np.array([[3., 0.], [0., 4.], [1., 2.]]), np.array([[3., 0., 1.], [0., 4., 2.]])]:
            r = svd.bidiagonalize(a)
            self.assertEqual(r["B"].shape, a.shape)
            self.assertEqual(r["U_left"].shape, (a.shape[0], a.shape[0]))
            self.assertEqual(r["V_right"].shape, (a.shape[1], a.shape[1]))
            self.assertClose(r["U_left"] @ r["B"] @ r["V_right"].T, a)
            self.assertLess(r["diagnostics"]["left_orthogonality_fro"], 1e-13)
            self.assertLess(r["diagnostics"]["right_orthogonality_fro"], 1e-13)
            self.assertEqual(r["diagnostics"]["structural_fro_scaled"], 0)
        # Wide final active row really may retain its superdiagonal.
        r = svd.bidiagonalize(np.array([[1., 2., 3.]]))
        self.assertNotEqual(r["B"][0, 1], 0)
        self.assertEqual(r["B"][0, 2], 0)

    def test_rational_rotation_independent_hand(self):
        a, b = np.array([3., -12 / 5]), np.array([4., 9 / 5])
        r = svd.jacobi_rotation(a, b)
        self.assertAlmostEqual(r["t"], 3 / 4, delta=1e-14)
        self.assertAlmostEqual(r["c"], 4 / 5, delta=1e-14)
        self.assertAlmostEqual(r["s"], 3 / 5, delta=1e-14)
        self.assertClose(r["a"], [0., -3.]); self.assertClose(r["b"], [5., 0.])
        result = svd.jacobi_columns(np.column_stack((a, b)))
        self.assertTrue(result["converged"])
        self.assertEqual(result["rotations"], 1)
        self.assertClose(result["raw_norms"], [3., 5.])
        self.assertLess(result["diagnostics"]["relative_invariant_fro"], 1e-13)

    def test_wrong_inplace_and_wrong_sorting_controls(self):
        a, b = np.array([3., -12 / 5]), np.array([4., 9 / 5])
        wrong_a = .8 * a - .6 * b
        wrong_b = .6 * wrong_a + .8 * b  # Deliberately reads the new first column.
        self.assertGreater(abs(float(wrong_a @ wrong_b)), .1)
        r = svd.jacobi_columns(np.column_stack((a, b)))
        u = r["C"] / r["raw_norms"]
        wrongly_sorted = (u * np.sort(r["raw_norms"])[::-1]) @ r["V"].T
        self.assertGreater(svd._norm(np.column_stack((a, b)) - wrongly_sorted), 1)

    def test_cap_zero_and_pivot_tie(self):
        a = np.array([[1., 1.], [0., 1.]])
        r = svd.jacobi_columns(a, max_rotations=0)
        self.assertFalse(r["converged"]); self.assertEqual(r["reason"], "rotation_cap")
        self.assertEqual(r["rotations"], 0); self.assertGreater(r["diagnostics"]["max_normalized_correlation"], .7)
        a = np.array([[1., 1., 1.], [0., 1., -1.]])
        r = svd.jacobi_columns(a, max_rotations=1)
        self.assertEqual(r["history"][0]["pair"], [0, 1])

    def test_zero_and_no_pair(self):
        for shape in [(3, 2), (2, 3)]:
            a = np.zeros(shape)
            b = svd.bidiagonalize(a)
            self.assertEqual(b["diagnostics"]["relative_reconstruction_fro"], 0)
            j = svd.jacobi_columns(a)
            self.assertTrue(j["converged"]); self.assertEqual(j["reason"], "zero_matrix")
            self.assertClose(j["raw_norms"], np.zeros(shape[1]))
        j = svd.jacobi_columns(np.array([[3.], [4.]]))
        self.assertTrue(j["converged"]); self.assertEqual(j["reason"], "no_pair")
        self.assertClose(j["raw_norms"], [5.])

    def test_weak_columns_not_silent_rank_deflation(self):
        a = np.array([[1., 1e-200], [0., 1e-200]])
        r = svd.jacobi_columns(a)
        self.assertTrue(r["converged"])
        self.assertGreater(r["raw_norms"][1], 0)
        self.assertAlmostEqual(r["raw_norms"][1] / 1e-200, 1, delta=1e-13)
        # Absolute squared Gram products underflow while normalized geometry
        # remains very poor: max-absolute-Gram pivot cannot proceed honestly.
        a = np.array([[1., 0., 0.], [0., 1e-200, 1e-200], [0., 0., 1e-200]])
        r = svd.jacobi_columns(a)
        self.assertFalse(r["converged"]); self.assertEqual(r["reason"], "zero_rounded_gram_pivot")
        self.assertEqual(r["diagnostics"]["gram_offdiag_fro_scaled"], 0)
        self.assertGreater(r["diagnostics"]["max_normalized_correlation"], .7)
        self.assertTrue(np.all(r["raw_norms"] > 0))

    def test_wide_raw_not_retained_only_convergence(self):
        r = svd.jacobi_columns(np.array([[1., 0., 1.], [0., 1., 1.]]), max_rotations=10)
        self.assertEqual(r["raw_norms"].size, 3)
        if np.all(r["raw_norms"] > 0):
            self.assertFalse(r["converged"])
            self.assertGreaterEqual(r["diagnostics"]["max_normalized_correlation"], .5 - 1e-13)
        self.assertLess(r["diagnostics"]["relative_invariant_fro"], 1e-13)

    def test_duplicate_columns_and_repeated_diagonal(self):
        repeated = svd.jacobi_columns(np.diag([3., 3., 1.]))
        self.assertTrue(repeated["converged"]); self.assertEqual(repeated["rotations"], 0)
        self.assertClose(repeated["raw_norms"], [3., 3., 1.])
        duplicate = svd.jacobi_columns(np.array([[1., 1.], [2., 2.], [3., 3.]]), max_rotations=10)
        self.assertLess(duplicate["diagnostics"]["relative_invariant_fro"], 1e-13)
        if duplicate["converged"]:
            self.assertLessEqual(duplicate["diagnostics"]["max_normalized_correlation"], 1e-12)
        # Do not presume a computed tiny scale is exactly zero from exact rank.
        self.assertEqual(duplicate["raw_norms"].size, 2)

    def test_range_loss_and_restoration_rejections(self):
        loss = np.diag([1e308, 1e-100])
        overflow = np.array([[np.finfo(np.float64).max, np.finfo(np.float64).max]])
        for operation in [svd.bidiagonalize, svd.jacobi_columns]:
            with self.assertRaisesRegex(ValueError, "range loss"):
                operation(loss)
            # A one-row bidiagonal B itself can stay representable even when
            # its eventual singular value cannot. Use the tall counterpart
            # to force an unrepresentable Householder diagonal.
            with self.assertRaises(ValueError):
                operation(overflow.T if operation is svd.bidiagonalize else overflow)

    def test_owned_readonly_strided_inputs(self):
        a = np.arange(1., 13.).reshape(3, 4)[:, ::2]
        a.setflags(write=False)
        original = a.copy()
        for operation in [svd.bidiagonalize, svd.jacobi_columns]:
            r = operation(a)
            self.assertTrue(np.array_equal(a, original))
            for value in r.values():
                if type(value) is np.ndarray:
                    self.assertFalse(np.shares_memory(a, value))
                    value.flat[0] = 999
            self.assertTrue(np.array_equal(a, original))

    def test_representation_and_setting_rejections(self):
        bad_arrays = [np.ones((2, 2), dtype=np.float32), np.ones((2, 2), dtype=int),
                      np.ones((2, 2), dtype=complex), np.zeros((0, 2)), np.ones(2),
                      np.array([[np.nan]]), np.ma.array([[1.]]), [[1.]]]
        for operation in [svd.bidiagonalize, svd.jacobi_columns]:
            for bad in bad_arrays:
                with self.subTest(operation=operation.__name__, value=str(type(bad))):
                    with self.assertRaises(ValueError): operation(bad)
        a = np.eye(2)
        for bad in [True, np.bool_(False), -1, math.inf, math.nan, "0.1", 10**1000]:
            with self.assertRaises(ValueError): svd.jacobi_columns(a, correlation_tol=bad)
        for bad in [True, np.bool_(False), -1, .5, "2"]:
            with self.assertRaises(ValueError): svd.jacobi_columns(a, max_rotations=bad)

    def test_recovered_tall_wide_thin_full_hand_shapes(self):
        tall = np.array([[3., 0.], [0., 4.], [0., 0.]])
        rational_tall = np.array([[3., 4.], [-12 / 5, 9 / 5], [0., 0.]])
        controls = [(tall, [4., 3.]), (tall.T, [4., 3.]),
                    (np.array([[3.], [4.], [0.]]), [5.]), (np.array([[3., 4., 0.]]), [5.]),
                    (rational_tall, [5., 3.]), (rational_tall.T, [5., 3.])]
        for operation in [svd.svd, svd.svd_direct]:
            for a, expected_scales in controls:
                for full in [False, True]:
                    r = operation(a, full_matrices=full)
                    m, n = a.shape; p = min(a.shape)
                    self.assertTrue(r["accepted"], r["reason"])
                    self.assertEqual(r["U"].shape, (m, m if full else p))
                    self.assertEqual(r["Vt"].shape, (n if full else p, n))
                    self.assertClose((r["U"][:, :p] * r["singular_values"]) @ r["Vt"][:p, :], a)
                    self.assertClose(r["singular_values"], expected_scales)
                    self.assertEqual(r["raw_scales"].size, p)
                    self.assertEqual(r["discarded_indices"].size, 0)
                    if m < n: self.assertIn(r["jacobi_orientation"], ["B.T", "A.T"])

    def test_zero_completion_and_repeated_projectors(self):
        for operation in [svd.svd, svd.svd_direct]:
            for shape in [(3, 2), (2, 3), (3, 3)]:
                for full in [False, True]:
                    r = operation(np.zeros(shape), full_matrices=full)
                    self.assertTrue(r["accepted"]); self.assertTrue(r["completion"]["success"])
                    self.assertEqual(r["represented_zero_indices"].size, min(shape))
                    self.assertClose(r["singular_values"], np.zeros(min(shape)))
                    self.assertClose(r["U"].T @ r["U"], np.eye(r["U"].shape[1]))
                    self.assertClose(r["Vt"] @ r["Vt"].T, np.eye(r["Vt"].shape[0]))
            r = operation(np.diag([3., 3., 1.]))
            self.assertTrue(r["accepted"])
            self.assertClose(r["U"][:, :2] @ r["U"][:, :2].T, np.diag([1., 1., 0.]))
            self.assertClose(r["Vt"][:2, :].T @ r["Vt"][:2, :], np.diag([1., 1., 0.]))
            zero_mode = operation(np.diag([5., 0., 0.]), full_matrices=True)
            self.assertTrue(zero_mode["accepted"]); self.assertEqual(zero_mode["represented_zero_indices"].size, 2)

    def test_explicit_truncation_equality_energy_and_conservative_failure(self):
        a = np.diag([4., 1., .25])
        r = svd.svd(a, truncate_rtol=.25)
        self.assertTrue(r["accepted"])
        self.assertClose(r["raw_scales_sorted"], [4., 1., .25])
        self.assertClose(r["singular_values"], [4., 0., 0.])
        self.assertClose(r["discarded_raw_scales"], [1., .25])
        self.assertAlmostEqual(r["discarded_columns_fro"], math.sqrt(17) / 4, delta=1e-13)
        self.assertEqual(r["discarded_indices"].size, 2)
        self.assertAlmostEqual(r["diagnostics"]["relative_reconstruction_fro"], math.sqrt(17) / math.sqrt(273), delta=1e-13)
        r = svd.svd(np.array([[1., 1.], [0., 1.]]), max_rotations=0, truncate_rtol=1)
        self.assertFalse(r["raw_jacobi_converged"]); self.assertFalse(r["accepted"])
        self.assertIn("raw_jacobi_converged", r["reason"])
        self.assertTrue(np.all(r["singular_values"] == 0))

    def test_positive_weak_and_unsuccessful_completion_not_hidden(self):
        a = np.diag([1., 1e-200])
        r = svd.svd(a)
        self.assertTrue(r["accepted"])
        self.assertGreater(r["singular_values"][1], 0)
        self.assertAlmostEqual(r["singular_values"][1] / 1e-200, 1, delta=1e-13)
        self.assertEqual(r["discarded_indices"].size, 0)
        # Deliberately invalid positive directions are never repaired as rank
        # metadata. Completion may return a candidate but its orthogonality fails.
        q, completion = svd._complete_columns(np.array([[1., 1.], [0., 0.]]), [True, True], 2)
        self.assertGreater(svd._orthogonality(q), 1)
        q, completion = svd._complete_columns(np.array([[2., 0.], [0., 0.]]), [True, False], 2)
        self.assertGreater(svd._orthogonality(q), 1)

    def test_truncation_exact_stored_float_cutoff_boundaries(self):
        tiny = float(np.nextafter(0., 1.))
        # Independently known: tiny/2 is positive but below representable range;
        # 3*tiny/2 lies strictly between tiny and 2*tiny. Rounded division can
        # produce zero or equality, neither of which defines the exact cutoff.
        self.assertEqual(tiny / 2., 0.)
        self.assertFalse(svd._at_relative_cutoff(tiny, 2., 0.))
        self.assertTrue(svd._at_relative_cutoff(tiny, 2., tiny))
        self.assertFalse(svd._at_relative_cutoff(3 * tiny, 2., tiny))
        self.assertTrue(svd._at_relative_cutoff(3 * tiny, 2., 2 * tiny))
        self.assertEqual((5 * tiny) / 2., 2 * tiny)
        self.assertFalse(svd._at_relative_cutoff(5 * tiny, 2., 2 * tiny))
        self.assertTrue(svd._at_relative_cutoff(1., 4., .25))
        self.assertFalse(svd._at_relative_cutoff(np.nextafter(1., 2.), 4., .25))
        largest = float(np.finfo(np.float64).max)
        self.assertTrue(svd._at_relative_cutoff(largest, largest, 2.))
        self.assertFalse(svd._at_relative_cutoff(largest, largest, .5))

    def test_zero_cutoff_keeps_subnormal_orthogonal_mode(self):
        tiny = float(np.nextafter(0., 1.))
        a = np.zeros((5, 2), dtype=np.float64)
        a[:4, 0] = 1.; a[4, 1] = tiny
        # Source norm is exactly 2 and the orthogonal second mode is tiny.
        # Include the wide A.T orientation and both thin/full recovery shapes.
        for matrix in [a, a.T]:
            for full in [False, True]:
                for cutoff in [None, 0., tiny]:
                    with self.subTest(shape=matrix.shape, full=full, cutoff=cutoff):
                        r = svd.svd_direct(matrix, full_matrices=full, truncate_rtol=cutoff)
                        self.assertTrue(r["raw_jacobi_converged"])
                        self.assertTrue(r["accepted"])
                        self.assertTrue(np.array_equal(r["raw_scales_sorted"], [2., tiny]))
                        expected = [2., 0.] if cutoff == tiny else [2., tiny]
                        self.assertTrue(np.array_equal(r["singular_values"], expected))
                        self.assertEqual(r["discarded_indices"].size, int(cutoff == tiny))
                        self.assertEqual(r["represented_zero_indices"].size, 0)
                        self.assertEqual(r["discarded_columns_fro"], tiny if cutoff == tiny else 0.)

    def test_recovery_ownership_and_boolean_contract(self):
        a = np.diag([3., 1.]); before = a.copy()
        r = svd.svd(a)
        for key in ["U", "singular_values", "Vt", "raw_scales", "raw_scales_sorted"]:
            self.assertFalse(np.shares_memory(a, r[key]))
        r["U"].flat[0] = 999; self.assertTrue(np.array_equal(a, before))
        for settings in [{"full_matrices": 1}, {"full_matrices": np.bool_(True)},
                         {"recovery_rtol": True}, {"recovery_rtol": -1},
                         {"recovery_rtol": 10**1000}, {"truncate_rtol": False},
                         {"truncate_rtol": -1}, {"truncate_rtol": math.inf}]:
            with self.assertRaises(ValueError): svd.svd(a, **settings)
        for a in [np.diag([1e308, 1e-100]), np.array([[np.finfo(np.float64).max, np.finfo(np.float64).max]])]:
            with self.assertRaises(ValueError): svd.svd(a)


if __name__ == "__main__":
    print("DEVELOPMENT hand/unit checks only — not principal-study evidence", flush=True)
    unittest.main(verbosity=2)
