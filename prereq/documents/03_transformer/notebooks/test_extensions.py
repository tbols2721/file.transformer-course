"""Independent fixtures for the second-half notebook mechanisms."""
import copy
import math
import unittest
import numpy as np
import reference as r
import backward as b
import training as t
import decoding as d


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.source = np.array([[3, 4, 0], [4, 3, 5]])
        self.decoder = np.array([[1, 4, 3], [1, 5, 3]])

    def test_complete_graph_tied_untied_depth_and_dropout(self):
        for layers, tied, dropout in ((1, False, 0.), (2, True, 0.), (6, True, 0.), (2, False, .1)):
            config = r.make_config(d_model=4, heads=2, d_ff=6, layers=layers,
                                   dropout=dropout, tie_embeddings=tied, shared_vocab=tied)
            params = r.initialize(config, 2)
            upstream = np.random.default_rng(5).normal(size=(2, 3, 7))
            result = b.directional_audit(params, config, self.source, self.decoder, upstream)
            self.assertLess(result['absolute_error'], 1e-6)

    def test_tying_adds_three_routes_into_one_leaf(self):
        tied = r.make_config(d_model=4, heads=2, d_ff=6, layers=1, dropout=0.,
                             tie_embeddings=True, shared_vocab=True)
        tp = r.initialize(tied, 13)
        untied = dict(tied, tie_embeddings=False)
        up = {name: value.copy() for name, value in tp.items() if name != 'shared_embedding'}
        up.update(source_embedding=tp['shared_embedding'].copy(), target_embedding=tp['shared_embedding'].copy())
        up['output.W'] = tp['shared_embedding'].T.copy()
        seed = np.random.default_rng(6).normal(size=(2, 3, 7))
        tl, tg = b.scalar_probe(tp, tied, self.source, self.decoder, seed)
        ul, ug = b.scalar_probe(up, untied, self.source, self.decoder, seed)
        self.assertEqual(tl, ul)
        expected = ug['source_embedding'] + ug['target_embedding'] + ug['output.W'].T
        np.testing.assert_allclose(tg['shared_embedding'], expected, atol=1e-13)
        self.assertNotIn('output.W', tp)

    def test_smoothed_loss_hand_values_and_mask(self):
        logits = np.log(np.array([[[.1, .2, .3, .4], [.4, .3, .2, .1]]]))
        loss, gradient, details = b.token_cross_entropy(logits, np.array([[3, 0]]), smoothing=.1)
        expected = -.05 * math.log(.2) - .05 * math.log(.3) - .9 * math.log(.4)
        self.assertAlmostEqual(loss, expected)
        np.testing.assert_allclose(details['distribution'][0, 0], [0, .05, .05, .9])
        np.testing.assert_allclose(gradient[0, 0], [.1, .15, .25, -.5])
        np.testing.assert_array_equal(gradient[0, 1], 0)
        for coordinate in range(4):
            plus, minus = logits.copy(), logits.copy()
            plus[0, 0, coordinate] += 1e-6; minus[0, 0, coordinate] -= 1e-6
            finite = (b.token_cross_entropy(plus, np.array([[3, 0]]), smoothing=.1)[0]
                      - b.token_cross_entropy(minus, np.array([[3, 0]]), smoothing=.1)[0]) / 2e-6
            self.assertAlmostEqual(finite, gradient[0, 0, coordinate], places=8)
        with self.assertRaises(ValueError):
            b.token_cross_entropy(logits, np.array([[0, 0]]))

    def test_noam_and_adam_literal_first_update(self):
        self.assertAlmostEqual(t.noam_rate(1, 4, 4), 1/16)
        self.assertAlmostEqual(t.noam_rate(4, 4, 4), 1/4)
        self.assertAlmostEqual(t.noam_rate(16, 4, 4), 1/8)
        params = {'x': np.array([2., -1.])}
        state = t.adam_initialize(params)
        updated, state = t.adam_step(params, {'x': np.array([.5, -.25])}, state, .1)
        np.testing.assert_allclose(updated['x'], [2-.1*.5/(.5+1e-9), -1+.1*.25/(.25+1e-9)])
        self.assertEqual(state['step'], 1)
        with self.assertRaises(ValueError):
            t.pack({'x': params['x'], 'alias': params['x']})

    def test_exact_rng_optimizer_continuation(self):
        data = t.reversal_partitions(train_count=8, validation_count=4, test_count=4)['train']
        config = r.make_config(d_model=4, heads=2, d_ff=6, layers=1, dropout=.1)
        params = r.initialize(config, 701); optimizer = t.adam_initialize(params)
        sampler, dropout = np.random.default_rng(702), np.random.default_rng(703)
        params, optimizer, _ = t.train_updates(params, optimizer, config, data, sampler, dropout, 2, batch_size=4)
        checkpoint = copy.deepcopy((params, optimizer, sampler.bit_generator.state, dropout.bit_generator.state))
        final, state, suffix = t.train_updates(params, optimizer, config, data, sampler, dropout, 3, batch_size=4)
        restored_params, restored_state, sampler_state, dropout_state = checkpoint
        restored_sampler, restored_dropout = np.random.default_rng(), np.random.default_rng()
        restored_sampler.bit_generator.state = sampler_state; restored_dropout.bit_generator.state = dropout_state
        replay, replay_state, replay_suffix = t.train_updates(restored_params, restored_state, config, data,
                                                            restored_sampler, restored_dropout, 3, batch_size=4)
        self.assertEqual(suffix, replay_suffix)
        for name in final: np.testing.assert_array_equal(final[name], replay[name])
        np.testing.assert_array_equal(state['theta'], replay_state['theta'])
        with self.assertRaises(ValueError):
            t.train_fixed(config, dict(data, role='validation'), updates=1, batch_size=4)

    def test_generation_probability_and_beam_fixture(self):
        def forbidden(prefix): return np.log([.45, .45, .05, .03, .02])
        selected = d.allowed_log_probabilities(forbidden, [1])
        self.assertAlmostEqual(np.exp(selected).sum(), .1)
        self.assertAlmostEqual(d.greedy_decode(forbidden)['log_probability'], math.log(.05))
        def search(prefix):
            p = [.05, .05, 0, .5, .4] if len(prefix) == 1 else [.1, .1, .05, .2, .55] if prefix == [1, 3] else [.05, .05, .85, .03, .02] if prefix == [1, 4] else [.1, .1, .4, .4, 0]
            with np.errstate(divide='ignore'): return np.log(p)
        self.assertEqual(d.greedy_decode(search)['tokens'], [3, 4, 2])
        self.assertEqual(d.beam_decode(search, width=2, alpha=0.)['tokens'], [4, 2])
        self.assertEqual(d.beam_decode(search, width=1)['tokens'], d.greedy_decode(search)['tokens'])
        self.assertAlmostEqual(d.length_penalty(1, .6), 1.)
        self.assertAlmostEqual(d.length_penalty(7, .6), 2**.6)
        def endless(prefix): return np.log([.05, .05, .05, .8, .05])
        self.assertFalse(d.greedy_decode(endless, max_tokens=2)['complete'])
        # At the budget boundary an unfinished high-rank path must beat a
        # retained low-rank EOS path; completion has no hidden priority.
        result = d.beam_decode(endless, width=2, alpha=0., max_tokens=1)
        self.assertEqual(result['tokens'], [3])
        self.assertFalse(result['complete'])
        self.assertTrue(any(item['complete'] for item in result['beam']))


if __name__ == '__main__':
    unittest.main()
