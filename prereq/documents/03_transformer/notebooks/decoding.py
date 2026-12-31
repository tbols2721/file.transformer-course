"""Visible generated-prefix search algorithms taught in notebook 10."""
import numpy as np
import reference as r


def log_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or not np.isfinite(logits).all():
        raise ValueError('finite vocabulary vector required')
    shifted = logits - logits.max()
    result = shifted - np.log(np.exp(shifted).sum())
    if not np.isfinite(result).all():
        raise ValueError('log-probability arithmetic overflow')
    return result


def model_step(parameters, config, source):
    """Build a transparent next-token callback; recompute encoder/prefix for clarity."""
    source = r.validate_tokens(source, config['vocab_size'])
    if source.shape[0] != 1:
        raise ValueError('this instructional search handles one source at a time')
    def step(prefix):
        decoder = np.asarray([prefix], dtype=np.int64)
        logits, _ = r.forward(source, decoder, parameters, config, training=False)
        return log_softmax(logits[0, -1])
    return step


def allowed_log_probabilities(step, prefix, pad_id=0, bos_id=1):
    """Suppress choices AFTER full-vocabulary normalization: do not renormalize."""
    log_probability = np.asarray(step(prefix), dtype=np.float64).copy()
    if log_probability.ndim != 1 or log_probability.size < 3 or np.isnan(log_probability).any() or np.isposinf(log_probability).any():
        raise ValueError('one full vocabulary log-probability vector required')
    if not np.isclose(np.exp(log_probability).sum(), 1., atol=1e-10, rtol=1e-10):
        raise ValueError('callback must return normalized full-vocabulary log probabilities')
    log_probability[[pad_id, bos_id]] = -np.inf
    if not np.isfinite(log_probability).any():
        raise ValueError('no allowed token has positive probability')
    return log_probability


def length_penalty(length, alpha=.6):
    """GNMT equation14; emitted length includes EOS, excludes the initial BOS."""
    if type(length) is not int or length <= 0 or not np.isfinite(alpha) or alpha < 0:
        raise ValueError('positive emitted length and finite nonnegative alpha required')
    return ((5 + length) / 6)**alpha


def greedy_decode(step, max_tokens=6, eos_id=2):
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError('positive generation budget required')
    tokens, score = [], 0.
    for _ in range(max_tokens):
        log_probability = allowed_log_probabilities(step, [1] + tokens)
        token = int(np.argmax(log_probability))
        tokens.append(token)
        score += float(log_probability[token])
        if token == eos_id:
            break
    return dict(tokens=tokens, log_probability=score, complete=tokens[-1] == eos_id,
                reason='EOS' if tokens[-1] == eos_id else 'maximum length reached')


def beam_decode(step, width=4, alpha=.6, max_tokens=6, eos_id=2):
    """Bounded approximate search; finished hypotheses retain their scores unchanged."""
    if any(type(x) is not int or x <= 0 for x in (width, max_tokens)):
        raise ValueError('positive beam width and generation budget required')
    length_penalty(1, alpha)
    beams = [dict(tokens=[], log_probability=0., complete=False)]
    for _ in range(max_tokens):
        candidates = []
        for hypothesis in beams:
            if hypothesis['complete']:
                candidates.append(hypothesis)
                continue
            log_probability = allowed_log_probabilities(step, [1] + hypothesis['tokens'])
            for token in np.flatnonzero(np.isfinite(log_probability)):
                tokens = hypothesis['tokens'] + [int(token)]
                score = hypothesis['log_probability'] + float(log_probability[token])
                candidates.append(dict(tokens=tokens, log_probability=score, complete=int(token) == eos_id))
        def ranking(hypothesis):
            return hypothesis['log_probability'] / length_penalty(len(hypothesis['tokens']), alpha)
        beams = sorted(candidates, key=lambda h: (-ranking(h), tuple(h['tokens'])))[:width]
        if all(h['complete'] for h in beams):
            break
    # Completion is a status, not a hidden priority over the declared rank.
    best = max(beams, key=ranking)
    return dict(best, ranking_score=ranking(best), beam=beams,
                reason='EOS' if best['complete'] else 'maximum length reached')


def generation_metrics(parameters, config, data, width=1, alpha=.6):
    """Generated prefixes, unlike teacher forcing, contain the model's own decisions."""
    exact, correct, total, complete = 0, 0, 0, 0
    for source, labels in zip(data['source'], data['targets']):
        step = model_step(parameters, config, source[None, :])
        result = greedy_decode(step, 6) if width == 1 else beam_decode(step, width, alpha, 6)
        reference = labels[labels != 0].tolist()
        predicted = result['tokens']
        exact += int(predicted == reference)
        correct += sum(a == b for a, b in zip(predicted, reference))
        total += len(reference)
        complete += int(result['complete'])
    return dict(exact=exact, examples=len(data['source']), token_matches=correct,
                reference_tokens=total, complete=complete)
