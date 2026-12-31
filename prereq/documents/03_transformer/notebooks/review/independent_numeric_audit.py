"""Bounded independent reviewer audit, separate from tutorial fixtures.

Run with the notebook project's interpreter. Numerical objectives and beam
oracles are defined here, rather than calling tutorial audit helpers. This is
evidence for the sampled finite configurations, not a proof of all inputs.
"""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import reference as r
import backward as b
import decoding as d


def source_hashes():
    names = ['reference.py', 'backward.py', 'training.py', 'decoding.py',
             'reference_provenance.json']
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in names}


def whole_graph_checks():
    source = np.array([[3, 6, 4, 0], [5, 3, 4, 0]])
    decoder = np.array([[1, 4, 3, 5], [1, 5, 3, 0]])
    source_keep = np.array([[True, False, True, False],
                            [True, True, False, False]])
    decoder_keep = np.array([[True, False, True, True],
                             [True, True, False, False]])
    upstream = np.random.default_rng(1103).normal(size=(2, 4, 7))
    configs = [(1, 4, 2, False, 0.), (2, 6, 3, True, 0.),
               (6, 4, 2, False, 0.), (2, 6, 3, False, .25),
               (6, 4, 2, True, 0.)]
    result = []
    for depth, width, heads, tied, dropout in configs:
        config = r.make_config(d_model=width, heads=heads, d_ff=width + 3,
                               layers=depth, tie_embeddings=tied,
                               shared_vocab=tied, dropout=dropout)
        params = r.initialize(config, 821)
        def objective(parameters):
            logits, _ = r.forward(source, decoder, parameters, config,
                                  source_keep, decoder_keep,
                                  training=dropout > 0,
                                  rng=np.random.default_rng(9917))
            return float(np.einsum('btv,btv->', logits, upstream))
        _, cache = r.forward(source, decoder, params, config,
                              source_keep, decoder_keep, training=dropout > 0,
                              rng=np.random.default_rng(9917))
        analytic = b.model_backward(upstream, cache, params, config)
        assert set(analytic) == set(params)
        sampling = np.random.default_rng(49)
        coordinates = []
        for name in sorted(params):
            flat_index = int(sampling.integers(params[name].size))
            coordinate = np.unravel_index(flat_index, params[name].shape)
            plus = {key: value.copy() for key, value in params.items()}
            minus = {key: value.copy() for key, value in params.items()}
            plus[name][coordinate] += 1e-6
            minus[name][coordinate] -= 1e-6
            numerical = (objective(plus) - objective(minus)) / 2e-6
            error = abs(numerical - analytic[name][coordinate])
            assert error < 2e-6, (config, name, coordinate, error)
            coordinates.append(dict(name=name, coordinate=list(map(int, coordinate)),
                                    analytic=float(analytic[name][coordinate]),
                                    numerical=numerical, absolute_error=float(error)))
        directions = []
        for seed in (151, 152, 153):
            rng = np.random.default_rng(seed)
            direction = {name: rng.normal(size=value.shape)
                         for name, value in params.items()}
            norm = np.sqrt(sum(np.sum(value**2) for value in direction.values()))
            direction = {name: value / norm for name, value in direction.items()}
            plus = {name: value + 1e-6 * direction[name] for name, value in params.items()}
            minus = {name: value - 1e-6 * direction[name] for name, value in params.items()}
            numerical = (objective(plus) - objective(minus)) / 2e-6
            reverse = float(sum(np.sum(analytic[name] * direction[name]) for name in params))
            error = abs(reverse - numerical)
            assert error < 2e-6, (config, seed, error)
            directions.append(dict(seed=seed, analytic=reverse, numerical=numerical,
                                   absolute_error=error))
        if not tied:
            # Token6 appears only at a hidden source key. Its residual/query
            # paths cannot affect any visible encoder key or decoder memory.
            np.testing.assert_array_equal(analytic['source_embedding'][6], 0.)
            np.testing.assert_array_equal(analytic['source_embedding'][0], 0.)
            changed = {name: value.copy() for name, value in params.items()}
            changed['source_embedding'][6] += 23.
            changed['source_embedding'][0] -= 37.
            assert objective(changed) == objective(params)
        result.append(dict(config=config, coordinates=coordinates, directions=directions,
                           hidden_source_and_decoder_keys=True,
                           hidden_source_embedding_isolated=not tied))
    return result


def local_hidden_keys():
    config = r.make_config(d_model=6, heads=3, d_ff=9, layers=1, dropout=0.)
    parameters = r.initialize(config, 712)
    rng = np.random.default_rng(65)
    query = rng.normal(size=(2, 3, 6))
    memory = rng.normal(size=(2, 4, 6))
    keep = np.array([[True, False, True, False], [True, True, False, False]])
    _, cache = r.multihead_forward(query, memory, parameters, 'decoder.0.cross', config,
                                   keep[:, None, None, :])
    _, dm, _ = r.multihead_backward(rng.normal(size=(2, 3, 6)), cache, config)
    np.testing.assert_array_equal(dm[~keep], 0.)
    return dict(hidden_memory_rows=int((~keep).sum()), exact_zero_coordinates=int(dm[~keep].size))


def loss_checks():
    rng = np.random.default_rng(799)
    logits = rng.normal(size=(2, 3, 7))
    targets = np.array([[3, 2, 0], [5, 4, 2]])
    records = []
    for smoothing in (0., .1):
        for custom in (False, True):
            keep = targets != 0
            if custom:
                keep[1, 1] = False
            value, analytic, details = b.token_cross_entropy(logits, targets, keep, smoothing)
            # Independent softmax/q construction and scalar CE.
            probabilities = np.exp(logits - logits.max(-1, keepdims=True))
            probabilities /= probabilities.sum(-1, keepdims=True)
            expected = 0.
            for batch, time in zip(*np.where(keep)):
                q = np.zeros(7)
                for token in range(1, 7):
                    q[token] = 1 - smoothing if token == targets[batch, time] else smoothing / 5
                expected -= float(np.dot(q, np.log(probabilities[batch, time]))) / int(keep.sum())
            assert abs(value - expected) < 1e-14
            errors = []
            for coordinate in np.ndindex(logits.shape):
                plus, minus = logits.copy(), logits.copy()
                plus[coordinate] += 1e-6
                minus[coordinate] -= 1e-6
                numerical = (b.token_cross_entropy(plus, targets, keep, smoothing)[0]
                             - b.token_cross_entropy(minus, targets, keep, smoothing)[0]) / 2e-6
                error = abs(numerical - analytic[coordinate])
                assert error < 1e-8
                errors.append(float(error))
            np.testing.assert_array_equal(analytic[~keep], 0.)
            np.testing.assert_allclose(analytic.sum(-1), 0., atol=1e-16)
            records.append(dict(smoothing=smoothing, custom_loss_mask=custom,
                                coordinates=len(errors), selected=int(keep.sum()),
                                maximum_absolute_error=max(errors)))
    return records


def append_padding():
    source = np.array([[3, 4, 0], [5, 3, 4]])
    targets = np.array([[4, 3, 2, 0], [4, 3, 5, 2]])
    records = []
    for depth, tied in itertools.product((2, 6), (False, True)):
        config = r.make_config(d_model=4, heads=2, d_ff=7, layers=depth,
                               dropout=0., tie_embeddings=tied, shared_vocab=tied)
        params = r.initialize(config, 221)
        loss, gradient, _ = b.loss_and_grad(params, config, source, targets, smoothing=.1)
        padded_loss, padded_gradient, _ = b.loss_and_grad(
            params, config, np.pad(source, ((0, 0), (0, 2))),
            np.pad(targets, ((0, 0), (0, 2))), smoothing=.1)
        assert abs(loss - padded_loss) < 1e-13
        error = max(float(np.max(np.abs(gradient[name] - padded_gradient[name])))
                    for name in gradient)
        assert error < 1e-12
        records.append(dict(depth=depth, tied=tied, loss_error=abs(loss-padded_loss),
                            maximum_gradient_error=error))
    return records


def exhaustive_search():
    rows = []
    for seed, budget, alpha in itertools.product((883, 884, 885), (1, 2, 3, 4), (0., .6)):
        def step(prefix):
            # Stable independent node seed: varying forbidden mass is intentional.
            node = seed
            for token in prefix:
                node = node * 7 + token
            p = np.random.default_rng(node).dirichlet(np.ones(5))
            return np.log(p)
        def leaves(tokens=(), logp=0.):
            if tokens and (tokens[-1] == 2 or len(tokens) == budget):
                return [(tokens, logp)]
            node = step([1] + list(tokens))
            answer = []
            for token in (2, 3, 4):
                answer.extend(leaves(tokens + (token,), logp + float(node[token])))
            return answer
        candidates = leaves()
        def score(row):
            tokens, logp = row
            return logp / (((5 + len(tokens)) / 6) ** alpha)
        expected = sorted(candidates, key=lambda row: (-score(row), row[0]))[0]
        actual = d.beam_decode(step, width=100, alpha=alpha, max_tokens=budget)
        assert tuple(actual['tokens']) == expected[0]
        assert abs(actual['log_probability'] - expected[1]) < 1e-14
        assert abs(actual['ranking_score'] - score(expected)) < 1e-14
        assert actual['complete'] == (expected[0][-1] == 2)
        assert d.beam_decode(step, width=1, alpha=alpha, max_tokens=budget)['tokens'] == d.greedy_decode(step, max_tokens=budget)['tokens']
        rows.append(dict(seed=seed, budget=budget, alpha=alpha,
                         exhaustive_leaves=len(candidates), best=list(expected[0]),
                         score=score(expected), complete=actual['complete']))
    return rows


if __name__ == '__main__':
    initial_hashes = source_hashes()
    graph = whole_graph_checks()
    result = dict(schema='independent_transformer_notebook_numeric_review_v1',
                  passed=True, source_sha256=initial_hashes,
                  reviewer_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  runtime=dict(python=sys.version.split()[0], numpy=np.__version__,
                               executable=sys.executable, prefix=sys.prefix),
                  whole_graph=graph, local_hidden_keys=local_hidden_keys(),
                  loss=loss_checks(), append_padding=append_padding(), beam=exhaustive_search(),
                  limits='Finite sampled CPU/NumPy configurations, not all-parameter proof, full WMT/BLEU, GPU evidence, original-width training, or learner mastery.')
    assert source_hashes() == initial_hashes, 'support sources changed during audit'
    target = Path(__file__).with_suffix('.json')
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=True, coordinate_samples=sum(len(row['coordinates']) for row in graph),
                         directional_samples=sum(len(row['directions']) for row in graph),
                         max_coordinate_error=max(c['absolute_error'] for row in graph for c in row['coordinates']),
                         result=str(target)), indent=2))
