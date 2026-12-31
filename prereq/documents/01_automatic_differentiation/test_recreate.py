"""Hand cases, invalid inputs, negative control, and the fixed CLI evidence."""

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import recreate as ad


class RecreationTests(unittest.TestCase):
    def test_forward_primitives_and_shared_polynomial(self):
        self.assertEqual(ad.d_add((2, -3), (5, 7)), (7, 4))
        self.assertEqual(ad.d_sub((2, -3), (5, 7)), (-3, -10))
        self.assertEqual(ad.d_mul((2, -3), (5, 7)), (10, -1))
        self.assertEqual(ad.d_log((1, 2)), (0, 2))
        self.assertEqual(ad.d_sin((0, -3)), (0, -3))
        x = ad.dual(2, 1)
        square = ad.d_mul(x, x)
        shared = ad.d_add(ad.d_add(square, x), square)  # 2*x*x+x, derivative 4*x+1.
        self.assertEqual(square, (4, 4))
        self.assertEqual(shared, (10, 9))
        self.assertAlmostEqual(ad.d_log(square)[1], 1.0)

    def test_paper_nodes_basis_and_mixed_direction(self):
        expected_primals = [2, 5, math.log(2), 10, math.sin(5), math.log(2)+10,
                            math.log(2)+10-math.sin(5)]
        trace = ad.forward_trace()
        self.assertEqual([node["node"] for node in trace], list(ad.LABELS))
        self.assertEqual([node["primal"] for node in trace], expected_primals)
        self.assertEqual([node["tangent"] for node in trace], [1, 0, 0.5, 5, 0, 5.5, 5.5])
        second = ad.forward_trace(direction=(0, 1))
        self.assertEqual([node["tangent"] for node in second], [0, 1, 0, 2, math.cos(5), 2, 2-math.cos(5)])
        mixed = ad.forward_trace(direction=(2, -3))
        self.assertAlmostEqual(mixed[-1]["tangent"], 5+3*math.cos(5))
        zero = ad.forward_trace(direction=(0, 0))
        self.assertTrue(all(node["tangent"] == 0 for node in zero))
        # Additional hand input, not a claim about the paper's recorded example.
        simple = ad.forward_trace((1, 0), (2, -3))
        self.assertEqual(simple[-1]["primal"], 0)
        self.assertEqual(simple[-1]["tangent"], 2)
        self.assertEqual(ad.reverse_trace((1, 0))["gradient"], [1, 0])

    def test_reverse_paper_accumulation_and_negative_control(self):
        trace = ad.reverse_trace()
        self.assertEqual(trace["gradient"], [5.5, 2-math.cos(5)])
        expected_edges = [("v5", "v4"), ("v5", "v3"), ("v4", "v1"), ("v4", "v2"),
                          ("v3", "v0"), ("v2", "v-1"), ("v2", "v0"), ("v1", "v-1")]
        self.assertEqual([(u["child"], u["parent"]) for u in trace["updates"]], expected_edges)
        self.assertEqual(trace["updates"][-1]["before"], 5)
        self.assertEqual(trace["updates"][-1]["contribution"], 0.5)
        self.assertEqual(trace["updates"][-1]["after"], 5.5)
        self.assertEqual(trace["updates"][-2]["before"], -math.cos(5))
        self.assertEqual(trace["updates"][-2]["contribution"], 2)
        control = ad.wrong_accumulation_control()
        self.assertEqual(control["gradient"], [0.5, 2])
        self.assertEqual(control["comparison"]["coordinate_passes"], [False, False])
        self.assertTrue(control["detected"])

    def test_reverse_duplicate_edges_fresh_seeds_and_inactive_nodes(self):
        # Leaves x=2; q=x*x; u=q+x; f=u+q. Later nodes do not affect f.
        tape = [(2.0, ()), (4.0, ((0, 2.0), (0, 2.0))),
                (6.0, ((1, 1.0), (0, 1.0))), (10.0, ((2, 1.0), (1, 1.0))),
                (7.0, ()), (17.0, ((3, 1.0), (4, 1.0)))]
        before = copy.deepcopy(tape)
        first, second = ad.backward(tape, 3), ad.backward(tape, 3, -0.5)
        self.assertEqual(first["adjoints"], [9, 2, 1, 1, 0, 0])
        self.assertEqual(second["adjoints"], [-4.5, -1, -0.5, -0.5, 0, 0])
        self.assertIsNot(first["adjoints"], second["adjoints"])
        self.assertEqual(ad.backward(tape, 3, 0)["adjoints"], [0]*6)
        self.assertEqual(ad.backward(tape, 0)["adjoints"], [1, 0, 0, 0, 0, 0])
        self.assertEqual(tape, before)

    def test_domains_invalid_numbers_and_structural_validation(self):
        for bad in (True, False, "2", None, float("nan"), float("inf"), -float("inf"), 10**1000):
            with self.subTest(number=type(bad).__name__):
                with self.assertRaises(ValueError):
                    ad.dual(bad)
                with self.assertRaises(ValueError):
                    ad.dual(1, bad)
        for pair in ([1, 2], (1,), (1, 2, 3), (1, True), (1, float("nan"))):
            with self.assertRaises(ValueError):
                ad.d_add(pair, (1, 0))
        for x in (0, -1, 5e-324):
            with self.assertRaises(ValueError):
                ad.d_log((x, 1))
            with self.assertRaises(ValueError):
                ad.reverse_trace((x, 1))
        with self.assertRaises(ValueError):
            ad.d_mul((1e308, 1), (2, 0))
        with self.assertRaises(ValueError):
            ad.d_add((1, 1e308), (1, 1e308))
        for point in ([], (1,), (1, 2, 3), (True, 2), (1, float("nan")), (0, 2)):
            with self.assertRaises(ValueError):
                ad.forward_trace(point)
        for direction in ((1,), (1, 2, 3), (0, True), (float("inf"), 0)):
            with self.assertRaises(ValueError):
                ad.forward_trace(direction=direction)
        malformed = [(), [(1.0, [])], [(True, ())], [(1.0, ((0, 1.0),))],
                     [(1.0, ()), (2.0, ((True, 1.0),))],
                     [(1.0, ()), (2.0, ((0, float("inf")),))],
                     [(1.0, ()), (2.0, ((2, 1.0),))]]
        for tape in malformed:
            with self.assertRaises(ValueError):
                ad.backward(tape, 0)
        for output in (-1, 1, True, 0.0):
            with self.assertRaises(ValueError):
                ad.backward([(1.0, ())], output)
        for seed in (True, float("inf"), 10**1000):
            with self.assertRaises(ValueError):
                ad.backward([(1.0, ())], 0, seed)
        tape = [(1.0, ()), (1.0, ((0, 1e308), (0, 1e308)))]
        before = copy.deepcopy(tape)
        with self.assertRaises(ValueError):
            ad.backward(tape, 1)
        self.assertEqual(tape, before)

    def test_numerical_oracle_stencils_and_comparator_boundaries(self):
        numerical = ad.finite_difference_gradient()
        self.assertTrue(ad.comparison(numerical["gradient"], [5.5, 2-math.cos(5)], ad.FD_ATOL, ad.FD_RTOL)["passed"])
        for stencil in numerical["stencils"]:
            self.assertLess(stencil["lower"], stencil["center"])
            self.assertLess(stencil["center"], stencil["upper"])
            self.assertEqual(stencil["span"], stencil["upper"]-stencil["lower"])
        for epsilon in (0, -1, True, float("inf"), 1e-30, 2, 1e308):
            with self.assertRaises(ValueError):
                ad.finite_difference_gradient(epsilon=epsilon)
        for args in (([], []), ([1], [1, 2]), ([True], [1]), ([float("nan")], [1])):
            with self.assertRaises(ValueError):
                ad.comparison(*args)
        with self.assertRaises(ValueError):
            ad.comparison([1e308], [-1e308])
        with self.assertRaises(ValueError):
            ad.comparison([1], [1], atol=1e308, rtol=1e308)
        with self.assertRaises(ValueError):
            ad.comparison([1], [1], atol=0)
        with self.assertRaises(ValueError):
            ad.comparison([1], [1], rtol=-1)

    def test_fixed_protocol_repeatability_and_provenance_diagnostics(self):
        result = ad.recreate()
        self.assertEqual(result, ad.recreate())
        self.assertTrue(result["passed"])
        self.assertEqual(result["protocol"]["point"], [2, 5])
        self.assertEqual(result["protocol"]["directions"], [[1, 0], [0, 1], [2, -3]])
        self.assertEqual(result["protocol"]["reverse_seeds"], [1, -0.5, 0])
        self.assertEqual(result["protocol"]["fd_epsilon"], 1e-5)
        self.assertEqual(len(result["comparisons"]), 29)
        self.assertTrue(all(check["passed"] for check in result["comparisons"].values()))
        ad.check_saved(result, copy.deepcopy(result))
        for field in ("runtime", "source_sha256"):
            changed = copy.deepcopy(result)
            changed[field] = {}
            with self.assertRaisesRegex(ValueError, field):
                ad.check_saved(result, changed)
        changed = copy.deepcopy(result)
        changed["value"] = -1
        with self.assertRaisesRegex(ValueError, "saved results differ"):
            ad.check_saved(result, changed)
        with self.assertRaises(ValueError):
            ad.check_saved(result, [])

    def test_cli_from_external_directory_and_saved_evidence(self):
        script = Path(__file__).resolve().with_name("recreate.py")
        saved = json.loads(script.with_name("results.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, "-B", str(script)], cwd=directory,
                                 capture_output=True, text=True, check=True)
            result = json.loads(run.stdout)
            ad.check_saved(result, saved)
            self.assertEqual(run.stderr, "")
            checked = subprocess.run([sys.executable, "-B", str(script), "--check"], cwd=directory,
                                     capture_output=True, text=True, check=True)
            self.assertEqual(checked.stdout, "PASS: recreation and saved evidence match\n")
            self.assertEqual(checked.stderr, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
