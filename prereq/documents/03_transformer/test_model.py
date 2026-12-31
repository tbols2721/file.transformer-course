"""Numerical and structural tests for the hand-differentiated Transformer.

Run: python3 -m unittest discover -s research/neural_networks/transformer -p 'test_model.py' -v
Finite differences check a concrete small network, not every possible input.
These tests establish local derivatives and causal structure, not translation
quality or successful learning on an unseen dataset; the experiment is separate.
"""

import unittest

import numpy as np

from model import (Transformer, attention, attention_backward, attention_forward,
                   layer_norm_backward, layer_norm_forward, sinusoidal_positions,
                   token_cross_entropy)


def finite_difference(array, scalar_function, step=1e-6):
    """Central differences over every coordinate; restore the original array."""
    derivative = np.empty_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        try:
            array[index] = original + step
            high = scalar_function()
            array[index] = original - step
            low = scalar_function()
            derivative[index] = (high - low) / (2 * step)
        finally:
            array[index] = original
    return derivative


class AttentionTests(unittest.TestCase):
    def test_independent_loop_oracle_and_mask(self):
        rng = np.random.default_rng(10)
        q, k, v = rng.normal(size=(2, 3, 2)), rng.normal(size=(2, 4, 2)), rng.normal(size=(2, 4, 3))
        keep = np.array([[True, False, True, False], [True, True, False, False], [False, True, True, True]])
        expected = np.zeros((2, 3, 3))
        for batch in range(2):
            for query in range(3):
                selected = np.flatnonzero(keep[query])
                scores = np.array([sum(q[batch, query, c] * k[batch, key, c] for c in range(2)) / np.sqrt(2)
                                   for key in selected])
                probabilities = np.exp(scores - max(scores))
                probabilities /= sum(probabilities)
                for p, key in zip(probabilities, selected):
                    expected[batch, query] += p * v[batch, key]
        actual, cache = attention_forward(q, k, v, keep)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
        self.assertTrue(np.all(cache[3][:, ~keep] == 0))
        np.testing.assert_allclose(cache[3].sum(axis=-1), 1.0, atol=1e-15)

    def test_all_attention_derivatives_with_mask(self):
        rng = np.random.default_rng(5)
        q, k, v = rng.normal(size=(2, 2, 3)), rng.normal(size=(2, 3, 3)), rng.normal(size=(2, 3, 2))
        keep = np.array([[True, False, True], [True, True, False]])
        output, cache = attention_forward(q, k, v, keep)
        upstream = rng.normal(size=output.shape)
        analytic = attention_backward(upstream, cache)
        for name, array, derivative in zip(("q", "k", "v"), (q, k, v), analytic):
            with self.subTest(input=name):
                numerical = finite_difference(array, lambda: float((attention(q, k, v, keep) * upstream).sum()))
                np.testing.assert_allclose(derivative, numerical, atol=7e-10, rtol=2e-6)

    def test_masked_keys_have_zero_derivative(self):
        q = np.array([[1., 2.]])
        k = np.array([[3., 4.], [5., 6.]])
        v = np.array([[7., 8.], [9., 10.]])
        output, cache = attention_forward(q, k, v, np.array([[True, False]]))
        np.testing.assert_array_equal(output, v[:1])
        dq, dk, dv = attention_backward(np.ones_like(output), cache)
        np.testing.assert_array_equal(dq, 0.)
        np.testing.assert_array_equal(dk, 0.)
        np.testing.assert_array_equal(dv, [[1., 1.], [0., 0.]])

    def test_invalid_inputs_fail_explicitly(self):
        q = np.ones((2, 3))
        for invalid in (np.zeros((2, 2), dtype=bool), np.ones((2, 2)), np.ones((4, 5), dtype=bool)):
            with self.subTest(mask=invalid), self.assertRaises(ValueError):
                attention(q, q, q, invalid)
        for bad_q in (np.ones(3), np.ones((1, 2, 3)), np.array([[np.nan, 0., 1.]]), np.ones((0, 3)), q * 1j):
            with self.subTest(query=bad_q), self.assertRaises(ValueError):
                attention(bad_q, q, q)
        with self.assertRaises(ValueError):
            attention(q, np.ones((2, 4)), q)


class PrimitiveTests(unittest.TestCase):
    def test_layer_norm_derivatives_and_constant_input(self):
        rng = np.random.default_rng(2)
        x, gain, bias = rng.normal(size=(2, 2, 3)), rng.normal(size=3), rng.normal(size=3)
        output, cache = layer_norm_forward(x, gain, bias)
        upstream = rng.normal(size=output.shape)
        analytic = layer_norm_backward(upstream, cache)
        for array, derivative in zip((x, gain, bias), analytic):
            numerical = finite_difference(array, lambda: float((layer_norm_forward(x, gain, bias)[0] * upstream).sum()))
            np.testing.assert_allclose(derivative, numerical, atol=1e-9, rtol=2e-6)
        constant, cache = layer_norm_forward(np.full((2, 3), 7.), np.ones(3), np.zeros(3))
        np.testing.assert_array_equal(constant, 0.)
        self.assertTrue(all(np.isfinite(item).all() for item in layer_norm_backward(np.ones((2, 3)), cache)))
        # Rank-one input must preserve per-channel gain/bias derivatives.
        y, cache = layer_norm_forward(np.array([1., 2., 4.]), np.ones(3), np.zeros(3))
        dx, dgain, dbias = layer_norm_backward(np.ones(3), cache)
        np.testing.assert_array_equal(dgain, y)
        np.testing.assert_array_equal(dbias, np.ones(3))

    def test_sinusoidal_formula_and_odd_width(self):
        positions = sinusoidal_positions(3, 5)
        for pos in range(3):
            for channel in range(5):
                angle = pos / (10000 ** (2 * (channel // 2) / 5))
                self.assertAlmostEqual(positions[pos, channel], np.sin(angle) if channel % 2 == 0 else np.cos(angle))
        np.testing.assert_array_equal(positions[0], [0., 1., 0., 1., 0.])

    def test_stable_cross_entropy_and_gradient(self):
        logits = np.array([[[1000., 999., -1000.], [-1000., 0., 1000.]]])
        targets = np.array([[1, 0]])
        loss, gradient = token_cross_entropy(logits, targets)
        self.assertAlmostEqual(loss, (1. + np.log1p(np.exp(-1.)) + 2000.) / 2)
        numerical = finite_difference(logits, lambda: token_cross_entropy(logits, targets)[0], step=1e-4)
        np.testing.assert_allclose(gradient, numerical, atol=1e-9, rtol=2e-6)
        np.testing.assert_allclose(gradient.sum(axis=-1), 0., atol=1e-15)
        with self.assertRaises(ValueError):
            token_cross_entropy(logits, targets.astype(float))
        with self.assertRaises(ValueError):
            token_cross_entropy(logits, np.array([[1, 3]]))


class TransformerTests(unittest.TestCase):
    def test_all_parameter_coordinates_by_finite_difference(self):
        model = Transformer(vocab_size=5, d_model=4, heads=2, d_ff=5, seed=17)
        # Repeated tokens exercise scatter-add; source and decoder lengths differ.
        source = np.array([[1, 1, 2], [3, 2, 3]])
        decoder = np.array([[0, 2], [0, 3]])
        targets = np.array([[2, 1], [3, 2]])
        _, gradients = model.loss_and_grad(source, decoder, targets)
        self.assertEqual(set(gradients), set(model.parameters))
        for name, parameter in model.parameters.items():
            with self.subTest(parameter=name):
                numerical = finite_difference(parameter, lambda: token_cross_entropy(model.forward(source, decoder), targets)[0])
                np.testing.assert_allclose(gradients[name], numerical, atol=2e-8, rtol=2e-5,
                                           err_msg=f"manual derivative mismatch: {name}")
                self.assertEqual(parameter.dtype, np.dtype("float64"))
        np.testing.assert_array_equal(gradients["source_embedding"][0], 0.)
        np.testing.assert_array_equal(gradients["target_embedding"][4], 0.)

    def test_causal_forward_and_source_dependency(self):
        model = Transformer(vocab_size=7, seed=9)
        source = np.array([[1, 2, 3, 4]])
        decoder = np.array([[0, 1, 2, 3]])
        before = model.forward(source, decoder)
        decoder[:, 2:] = [[6, 5]]
        after = model.forward(source, decoder)
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
        self.assertGreater(np.max(np.abs(before[:, 2:] - after[:, 2:])), 1e-4)
        changed_source = model.forward(np.array([[5, 5, 6, 6]]), decoder)
        self.assertGreater(np.max(np.abs(after[:, 0] - changed_source[:, 0])), 1e-4)

    def test_parameter_gradient_descent_reduces_loss(self):
        model = Transformer(vocab_size=5, d_model=8, heads=2, d_ff=12, seed=3)
        source = np.array([[1, 2, 3], [3, 1, 2], [2, 3, 1]])
        decoder = np.column_stack((np.zeros(3, dtype=int), source[:, :-1]))
        initial = model.loss_and_grad(source, decoder, source)[0]
        for _ in range(15):
            _, gradients = model.loss_and_grad(source, decoder, source)
            for name in model.parameters:
                model.parameters[name] -= .03 * gradients[name]
        final = model.loss_and_grad(source, decoder, source)[0]
        self.assertLess(final, initial * .8)

    def test_greedy_matches_explicit_autoregressive_loop(self):
        model = Transformer(vocab_size=6, d_model=8, heads=2, d_ff=12, seed=8)
        source = np.array([[1, 2, 3], [4, 3, 2]])
        prefix = np.zeros((2, 1), dtype=int)
        for _ in range(4):
            next_ids = model.forward(source, prefix)[:, -1].argmax(axis=-1)
            prefix = np.column_stack((prefix, next_ids))
        np.testing.assert_array_equal(model.greedy(source, bos_id=0, length=4), prefix[:, 1:])

    def test_input_validation(self):
        for arguments in ({"heads": 3}, {"d_model": 1}, {"vocab_size": 0}, {"d_ff": True}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                Transformer(**arguments)
        model = Transformer(vocab_size=5)
        source, decoder = np.array([[1, 2]]), np.array([[0, 1]])
        for invalid in (np.array([[5, 1]]), np.array([[-1, 1]]), np.array([[1., 2.]]), np.array([1, 2]), np.zeros((0, 2), dtype=int)):
            with self.subTest(tokens=invalid), self.assertRaises(ValueError):
                model.forward(invalid, decoder)
        with self.assertRaises(ValueError):
            model.forward(source, np.array([[0, 1], [0, 2]]))
        with self.assertRaises(ValueError):
            model.greedy(source, bos_id=5, length=2)
        with self.assertRaises(ValueError):
            model.greedy(source, bos_id=0, length=0)
        with self.assertRaises(ValueError):
            model.loss_and_grad(source, decoder, np.array([[1]]))


if __name__ == "__main__":
    unittest.main()
