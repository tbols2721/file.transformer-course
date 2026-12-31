import unittest
import numpy as np
from recreate import Adam, accuracies, dataset, pack, restore, shifted, structural_controls
from model import Transformer

class ExperimentTests(unittest.TestCase):
    def test_split_contract(self):
        splits = dataset()
        self.assertEqual([len(v) for v in splits.values()], [160, 48, 48])
        all_rows = [tuple(row) for v in splits.values() for row in v]
        self.assertEqual(len(set(all_rows)), 256)
        for source in splits.values():
            target = source[:, ::-1]
            decoder = shifted(target)
            np.testing.assert_array_equal(decoder[:, 0], 0)
            np.testing.assert_array_equal(decoder[:, 1:], target[:, :-1])
            np.testing.assert_array_equal(target[:, ::-1], source)

    def test_metrics(self):
        target = np.array([[1, 2], [3, 4]])
        self.assertEqual(accuracies(target, target), {'token_accuracy': 1., 'exact_accuracy': 1.})
        self.assertEqual(accuracies(np.array([[1, 0], [3, 4]]), target), {'token_accuracy': .75, 'exact_accuracy': .5})

    def test_adapter(self):
        model = Transformer(vocab_size=5)
        original = {name: value.copy() for name, value in model.parameters.items()}
        theta = pack(model.parameters)
        restore(model.parameters, theta)
        for name in original:
            np.testing.assert_array_equal(original[name], model.parameters[name])
        gradient = np.linspace(-2, 2, len(theta), dtype=np.float64)
        adam = Adam(theta, alpha=.003)
        adam.step(gradient)
        expected = theta - .003 * gradient / (np.abs(gradient) + 1e-8)
        np.testing.assert_allclose(adam.parameters, expected, rtol=0, atol=1e-15)
        restore(model.parameters, adam.parameters)
        np.testing.assert_array_equal(pack(model.parameters), adam.parameters)

    def test_generated_sequence_teacher_forcing_agreement(self):
        model = Transformer(vocab_size=5, seed=19)
        source = np.array([[1, 2, 3, 4], [4, 4, 2, 1]])
        generated = model.greedy(source, 0, 4)
        logits = model.forward(source, shifted(generated))
        np.testing.assert_array_equal(logits.argmax(axis=-1), generated)

    def test_structural_controls(self):
        result = structural_controls()
        self.assertTrue(result['future_mask_control_detected'])
        self.assertTrue(result['right_shift_control_detected'])
        self.assertEqual(result['unshifted_identity_accuracy'], 1.)
        self.assertEqual(result['shifted_identity_accuracy'], 0.)

if __name__ == '__main__':
    unittest.main()
