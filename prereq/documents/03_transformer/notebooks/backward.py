"""Visible whole-graph reverse operations taught in notebook 06, and loss in 07."""
import numpy as np
import reference as r


def add_gradients(total, updates):
    """Multiple paths to one owned coordinate add; they never overwrite."""
    for name, value in updates.items():
        if name not in total or total[name].shape != value.shape:
            raise ValueError('gradient name or shape mismatch: ' + name)
        total[name] += value


def reverse_norm(upstream, cache, prefix, gradients):
    dx, gain, bias = r.layernorm_backward(upstream, cache)
    add_gradients(gradients, {prefix + '.gain': gain, prefix + '.bias': bias})
    return dx


def reverse_encoder(upstream, cache, prefix, config, gradients):
    residual = reverse_norm(upstream, cache['norm2'], prefix + '.norm2', gradients)
    branch = r.dropout_backward(residual, cache['ff_dropout'])
    from_ff, local = r.ff_backward(branch, cache['ff'])
    add_gradients(gradients, local)
    before_norm = residual + from_ff
    residual = reverse_norm(before_norm, cache['norm1'], prefix + '.norm1', gradients)
    branch = r.dropout_backward(residual, cache['self_dropout'])
    from_query, from_memory, local = r.multihead_backward(branch, cache['self'], config)
    add_gradients(gradients, local)
    # The same encoder input supplied q and both k/v: all routes reach that input.
    return residual + from_query + from_memory


def reverse_decoder(upstream, cache, prefix, config, gradients):
    residual = reverse_norm(upstream, cache['norm3'], prefix + '.norm3', gradients)
    branch = r.dropout_backward(residual, cache['ff_dropout'])
    from_ff, local = r.ff_backward(branch, cache['ff'])
    add_gradients(gradients, local)
    residual = reverse_norm(residual + from_ff, cache['norm2'], prefix + '.norm2', gradients)
    branch = r.dropout_backward(residual, cache['cross_dropout'])
    from_query, from_encoder, local = r.multihead_backward(branch, cache['cross'], config)
    add_gradients(gradients, local)
    residual = reverse_norm(residual + from_query, cache['norm1'], prefix + '.norm1', gradients)
    branch = r.dropout_backward(residual, cache['self_dropout'])
    from_query, from_memory, local = r.multihead_backward(branch, cache['self'], config)
    add_gradients(gradients, local)
    return residual + from_query + from_memory, from_encoder


def model_backward(dlogits, cache, params, config):
    """Reverse the complete encoder/decoder graph, including shared embeddings."""
    expected = (*cache['decoder_final'].shape[:2], config['vocab_size'])
    if np.asarray(dlogits).shape != expected or not np.isfinite(dlogits).all():
        raise ValueError('finite upstream matching logits required')
    gradients = {name: np.zeros_like(value) for name, value in params.items()}
    decoder, dw, db = r.linear_backward(dlogits, cache['output'])
    add_gradients(gradients, {'output.b': db})
    if cache['tied']:
        add_gradients(gradients, {'shared_embedding': dw.T})
    else:
        add_gradients(gradients, {'output.W': dw})
    memory = np.zeros_like(cache['memory'])
    for layer in reversed(range(config['layers'])):
        decoder, cross = reverse_decoder(decoder, cache['decoder'][layer],
                                         f'decoder.{layer}', config, gradients)
        memory += cross
    decoder = r.dropout_backward(decoder, cache['decoder_dropout'])
    name = 'shared_embedding' if cache['tied'] else 'target_embedding'
    add_gradients(gradients, {name: r.embedding_backward(decoder, cache['decoder_embedding'])})
    for layer in reversed(range(config['layers'])):
        memory = reverse_encoder(memory, cache['encoder'][layer],
                                 f'encoder.{layer}', config, gradients)
    memory = r.dropout_backward(memory, cache['source_dropout'])
    name = 'shared_embedding' if cache['tied'] else 'source_embedding'
    add_gradients(gradients, {name: r.embedding_backward(memory, cache['source_embedding'])})
    if not all(np.isfinite(value).all() for value in gradients.values()):
        raise ValueError('gradient arithmetic overflow')
    return gradients


def scalar_probe(params, config, source, decoder, upstream, rng_seed=991):
    """A scalar objective known before token CE: dot every logit with a supplied seed."""
    logits, cache = r.forward(source, decoder, params, config,
                              training=config['dropout'] > 0,
                              rng=np.random.default_rng(rng_seed))
    return float(np.sum(logits * upstream)), model_backward(upstream, cache, params, config)


def directional_audit(params, config, source, decoder, upstream, seed=19, h=1e-6):
    """Compare a whole-vector directional derivative with an independent central difference."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError('positive finite perturbation required')
    _, gradients = scalar_probe(params, config, source, decoder, upstream)
    rng = np.random.default_rng(seed)
    direction = {name: rng.normal(size=value.shape) for name, value in params.items()}
    norm = np.sqrt(sum(np.sum(value * value) for value in direction.values()))
    direction = {name: value / norm for name, value in direction.items()}
    plus = {name: value + h * direction[name] for name, value in params.items()}
    minus = {name: value - h * direction[name] for name, value in params.items()}
    a = scalar_probe(plus, config, source, decoder, upstream)[0]
    b = scalar_probe(minus, config, source, decoder, upstream)[0]
    finite_difference = (a - b) / (2 * h)
    reverse = sum(np.sum(gradients[name] * direction[name]) for name in params)
    return dict(reverse=float(reverse), finite_difference=finite_difference,
                absolute_error=abs(float(reverse) - finite_difference))


def token_cross_entropy(logits, targets, loss_keep=None, smoothing=0., pad_id=0, bos_id=1):
    """Mean over selected tokens; smoothing excludes PAD but includes BOS in support."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or targets.dtype.kind not in 'iu':
        raise ValueError('logits(B,T,V) and integer targets(B,T) required')
    vocabulary = logits.shape[-1]
    if vocabulary <= 2 or not np.isfinite(logits).all() or np.any(targets < 0) or np.any(targets >= vocabulary):
        raise ValueError('finite logits and in-vocabulary targets required')
    if not np.isfinite(smoothing) or not 0 <= smoothing < 1:
        raise ValueError('smoothing must be in [0,1)')
    keep = targets != pad_id if loss_keep is None else np.asarray(loss_keep)
    if keep.shape != targets.shape or keep.dtype != np.bool_:
        raise ValueError('loss_keep must be a boolean target-shaped array')
    count = int(keep.sum())
    if count == 0 or np.any((targets == pad_id) & keep) or np.any((targets == bos_id) & keep):
        raise ValueError('select at least one target; PAD/BOS cannot be selected gold labels')
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probability = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    probability = np.exp(log_probability)
    distribution = np.full_like(logits, smoothing / (vocabulary - 2))
    distribution[..., pad_id] = 0
    b, t = np.indices(targets.shape)
    distribution[b, t, targets] = 1 - smoothing
    distribution *= keep[..., None]
    per_token = -(distribution * log_probability).sum(axis=-1)
    loss = float(per_token.sum() / count)
    derivative = (probability * keep[..., None] - distribution) / count
    if not np.isfinite(loss) or not np.isfinite(derivative).all():
        raise ValueError('loss arithmetic overflow')
    return loss, derivative, dict(probability=probability, distribution=distribution,
                                 log_probability=log_probability, selected=count, per_token=per_token)


def loss_and_grad(params, config, source, targets, loss_keep=None, smoothing=0.,
                  training=False, rng=None):
    decoder = r.shift_targets(targets)
    logits, cache = r.forward(source, decoder, params, config, training=training, rng=rng)
    loss, dlogits, details = token_cross_entropy(logits, targets, loss_keep, smoothing)
    return loss, model_backward(dlogits, cache, params, config), details
