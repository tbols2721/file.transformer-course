"""Small explicit optimizer/data/training functions exposed in notebooks 08–09."""
import itertools
import math
import numpy as np
import reference as r
import backward as b


def pack(parameters):
    """Canonical storage only: no repeated array views for tied weights."""
    names = tuple(sorted(parameters))
    arrays = [parameters[name] for name in names]
    if not arrays or not all(isinstance(a, np.ndarray) and a.dtype == np.float64
                             and a.size and np.isfinite(a).all() for a in arrays):
        raise ValueError('nonempty finite float64 parameters required')
    if any(np.shares_memory(left, right) for i, left in enumerate(arrays) for right in arrays[i+1:]):
        raise ValueError('pack each shared parameter only once; aliases are not independent leaves')
    return np.concatenate([a.ravel() for a in arrays]), names, tuple(a.shape for a in arrays)


def unpack(vector, names, shapes):
    vector = np.asarray(vector, dtype=np.float64)
    sizes = [math.prod(shape) for shape in shapes]
    if vector.ndim != 1 or vector.size != sum(sizes) or not np.isfinite(vector).all():
        raise ValueError('finite vector matching all owned coordinates required')
    parts = np.split(vector, np.cumsum(sizes)[:-1])
    return {name: part.reshape(shape).copy() for name, shape, part in zip(names, shapes, parts)}


def noam_rate(step, d_model, warmup=4000, factor=1.):
    """Original inverse-square-root law; the first optimizer update is step1."""
    if any(type(x) is not int or x <= 0 for x in (step, d_model, warmup)):
        raise ValueError('positive integer step, model width, and warmup required')
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('positive finite schedule factor required')
    return factor * d_model**-.5 * min(step**-.5, step * warmup**-1.5)


def adam_initialize(parameters, beta1=.9, beta2=.98, epsilon=1e-9):
    theta, names, shapes = pack(parameters)
    if not 0 <= beta1 < 1 or not 0 <= beta2 < 1 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Adam decay in [0,1) and positive epsilon required')
    return dict(theta=theta, names=names, shapes=shapes, m=np.zeros_like(theta),
                v=np.zeros_like(theta), step=0, beta1=beta1, beta2=beta2, epsilon=epsilon)


def adam_step(parameters, gradients, state, rate):
    theta, names, shapes = pack(parameters)
    gradient, grad_names, grad_shapes = pack(gradients)
    if (names, shapes) != (state['names'], state['shapes']) or (grad_names, grad_shapes) != (names, shapes):
        raise ValueError('optimizer and gradients must match the canonical parameter inventory')
    if not np.array_equal(theta, state['theta']) or not np.isfinite(rate) or rate <= 0:
        raise ValueError('owned optimizer parameters and a positive finite rate required')
    step = state['step'] + 1
    m = state['beta1'] * state['m'] + (1 - state['beta1']) * gradient
    v = state['beta2'] * state['v'] + (1 - state['beta2']) * gradient**2
    corrected_m = m / (1 - state['beta1']**step)
    corrected_v = v / (1 - state['beta2']**step)
    updated = theta - rate * corrected_m / (np.sqrt(corrected_v) + state['epsilon'])
    if not np.isfinite(updated).all() or not np.isfinite(m).all() or not np.isfinite(v).all():
        raise ValueError('optimizer arithmetic overflow')
    new_state = dict(state, theta=updated.copy(), m=m, v=v, step=step)
    return unpack(updated, names, shapes), new_state


def clip_gradients(gradients, maximum=1.):
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError('positive finite gradient-norm limit required')
    vector, _, _ = pack(gradients)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm):
        raise ValueError('gradient norm overflow')
    scale = min(1., maximum / norm) if norm else 1.
    return {name: value * scale for name, value in gradients.items()}, norm


def reversal_partitions(seed=1701, train_count=64, validation_count=24, test_count=24):
    """A declared finite population, shuffled once; source sequences never overlap."""
    examples = [row for length in (2, 3, 4) for row in itertools.product(range(3, 7), repeat=length)]
    counts = (train_count, validation_count, test_count)
    if any(type(x) is not int or x <= 0 for x in counts) or sum(counts) > len(examples):
        raise ValueError('positive partition sizes within the finite population required')
    order = np.random.default_rng(seed).permutation(len(examples))
    partitions = {}
    cursor = 0
    for role, count in zip(('train', 'validation', 'test'), counts):
        indices = order[cursor:cursor+count]
        source = np.zeros((count, 4), dtype=np.int64)
        targets = np.zeros((count, 5), dtype=np.int64)
        for j, index in enumerate(indices):
            tokens = examples[int(index)]
            source[j, :len(tokens)] = tokens
            targets[j, :len(tokens)] = tokens[::-1]
            targets[j, len(tokens)] = 2  # EOS is part of the target and loss.
        partitions[role] = dict(role=role, source=source, targets=targets, identities=indices.copy())
        cursor += count
    return partitions


def evaluate_teacher_forced(parameters, config, data):
    logits, _ = r.forward(data['source'], r.shift_targets(data['targets']), parameters, config)
    loss, _, details = b.token_cross_entropy(logits, data['targets'], smoothing=0.)
    keep = data['targets'] != 0
    correct = (logits.argmax(axis=-1) == data['targets']) & keep
    return dict(loss=loss, correct_tokens=int(correct.sum()), selected_tokens=int(keep.sum()),
                token_accuracy=float(correct.sum() / keep.sum()))


def train_updates(parameters, optimizer, config, data, sampler, dropout_rng,
                  updates, batch_size=8, warmup=20, smoothing=.1):
    """Continue from full caller-owned model, optimizer, and two RNG states."""
    if data.get('role') != 'train' or type(updates) is not int or updates <= 0:
        raise ValueError('train role and positive fixed update budget required')
    if type(batch_size) is not int or not 1 <= batch_size <= len(data['source']):
        raise ValueError('batch size must select at least one available training row')
    records = []
    for _ in range(updates):
        step = optimizer['step'] + 1
        indices = sampler.choice(len(data['source']), batch_size, replace=False)
        source, targets = data['source'][indices], data['targets'][indices]
        loss, gradients, details = b.loss_and_grad(parameters, config, source, targets,
                                                 smoothing=smoothing, training=True, rng=dropout_rng)
        gradients, norm = clip_gradients(gradients, 1.)
        rate = noam_rate(step, config['d_model'], warmup)
        parameters, optimizer = adam_step(parameters, gradients, optimizer, rate)
        records.append(dict(step=step, loss=loss, selected_tokens=details['selected'],
                            gradient_norm=norm, rate=rate, indices=indices.tolist()))
    return parameters, optimizer, records


def train_fixed(config, data, updates=120, seed=701, batch_size=8, warmup=20, smoothing=.1):
    """Initialize one declared run; preserve weak outcomes rather than tuning afterward."""
    parameters = r.initialize(config, seed)
    optimizer = adam_initialize(parameters)
    sampler = np.random.default_rng(seed + 1)
    dropout_rng = np.random.default_rng(seed + 2)
    parameters, optimizer, records = train_updates(parameters, optimizer, config, data,
                                                   sampler, dropout_rng, updates,
                                                   batch_size, warmup, smoothing)
    return parameters, optimizer, records
