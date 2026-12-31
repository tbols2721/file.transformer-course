"""Frozen tiny reversal study. See PROTOCOL.md before execution."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from model import Transformer, token_cross_entropy

HERE = Path(__file__).resolve().parent
# Staging and installed copies use the same explicit course root fallback.
ROOT = next((p for p in HERE.parents if (p / 'WORKSPACE_SCOPE.md').exists()), Path('/home/learner/file.oai'))
ADAM_PATH = ROOT / 'documents/02_adam/adam.py'
spec = importlib.util.spec_from_file_location('course_adam', ADAM_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Adam = module.Adam


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def dataset():
    all_source = np.array(list(itertools.product(range(1, 5), repeat=4)), dtype=np.int64)
    order = np.random.default_rng(20261004).permutation(256)
    return {name: all_source[ids] for name, ids in (
        ('train', order[:160]), ('validation', order[160:208]), ('test', order[208:]))}


def shifted(target):
    return np.concatenate((np.zeros((len(target), 1), dtype=np.int64), target[:, :-1]), axis=1)


def pack(arrays):
    return np.concatenate([value.reshape(-1) for value in arrays.values()])


def restore(parameters, vector):
    offset = 0
    for value in parameters.values():
        value[...] = vector[offset:offset + value.size].reshape(value.shape)
        offset += value.size
    if offset != len(vector):
        raise ValueError('parameter vector length mismatch')


def accuracies(predicted, target):
    correct = predicted == target
    return {'token_accuracy': float(correct.mean()), 'exact_accuracy': float(correct.all(axis=1).mean())}


def metrics(model, source, target):
    logits = model.forward(source, shifted(target))
    return {'cross_entropy': token_cross_entropy(logits, target)[0],
            **accuracies(model.greedy(source, 0, 4), target)}


def baselines(splits):
    counts = np.ones((4, 4), dtype=np.float64)
    train_target = splits['train'][:, ::-1]
    for position in range(4):
        counts[position] += np.bincount(train_target[:, position], minlength=5)[1:]
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    prediction = probabilities.argmax(axis=1) + 1
    out = {}
    for name, source in splits.items():
        target = source[:, ::-1]
        ce = -np.log(probabilities[np.arange(4)[None, :], target - 1]).mean()
        out[name] = {'identity': accuracies(source, target), 'position_marginal': {
            'cross_entropy': float(ce), **accuracies(np.broadcast_to(prediction, target.shape), target)}}
    return {'position_probabilities': probabilities.tolist(), 'position_argmax': prediction.tolist(), 'splits': out}


def structural_controls():
    from model import attention
    q = np.ones((2, 1))
    k = np.zeros((2, 1))
    v = np.array([[1.], [2.]])
    changed = np.array([[1.], [20.]])
    mask = np.tril(np.ones((2, 2), dtype=bool))
    safe = attention(q, k, v, mask)[0, 0] == attention(q, k, changed, mask)[0, 0]
    faulty = attention(q, k, v)[0, 0] != attention(q, k, changed)[0, 0]
    # A diagonal identity readout of one-hot decoder tokens demonstrates own-label exposure.
    target = np.array([[1, 2, 3, 4]])
    leaky_readout = np.eye(5)[target].argmax(axis=-1)
    safe_readout = np.eye(5)[shifted(target)].argmax(axis=-1)
    return {'future_mask_control_detected': bool(safe and faulty),
            'unshifted_identity_accuracy': float((leaky_readout == target).mean()),
            'shifted_identity_accuracy': float((safe_readout == target).mean()),
            'right_shift_control_detected': bool(np.array_equal(leaky_readout, target) and not np.array_equal(safe_readout, target))}


def run():
    splits = dataset()
    record = {'schema': 'transformer_reversal_v1', 'split_sources': {k: v.tolist() for k, v in splits.items()},
              'split_hash': digest_bytes(b''.join(v.tobytes() for v in splits.values())),
              'baselines': baselines(splits), 'structural_controls': structural_controls(), 'runs': []}
    for seed in (0, 1, 2):
        model = Transformer(vocab_size=5, d_model=16, heads=2, d_ff=32, seed=seed)
        optimizer = Adam(pack(model.parameters), alpha=.003)
        rng = np.random.default_rng(1000 + seed)
        loss_history = []
        checkpoints = []
        checkpoints.append({'update': 0, 'train': metrics(model, splits['train'], splits['train'][:, ::-1]),
                            'validation': metrics(model, splits['validation'], splits['validation'][:, ::-1])})
        for update in range(1, 601):
            within_epoch = (update - 1) % 5
            if within_epoch == 0:
                order = rng.permutation(160)
            source = splits['train'][order[within_epoch * 32:(within_epoch + 1) * 32]]
            target = source[:, ::-1]
            loss, gradients = model.loss_and_grad(source, shifted(target), target)
            if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
                raise ValueError('nonfinite training arithmetic')
            loss_history.append(loss)
            optimizer.step(pack(gradients))
            restore(model.parameters, optimizer.parameters)
            if update in (100, 200, 400, 600):
                checkpoints.append({'update': update, 'train': metrics(model, splits['train'], splits['train'][:, ::-1]),
                                    'validation': metrics(model, splits['validation'], splits['validation'][:, ::-1])})
        final = {name: metrics(model, source, source[:, ::-1]) for name, source in splits.items()}
        corrupt = {name: metrics(model, np.roll(source, 1, axis=0), source[:, ::-1]) for name, source in splits.items()}
        record['runs'].append({'seed': seed, 'parameter_count': len(optimizer.parameters), 'mini_batch_losses': loss_history,
                               'checkpoints': checkpoints, 'final': final, 'source_rotated_control': corrupt,
                               'parameter_hash': digest_bytes(optimizer.parameters.tobytes()),
                               'training_cross_entropy_decreased': final['train']['cross_entropy'] < checkpoints[0]['train']['cross_entropy']})
    record['means'] = {split: {key: float(np.mean([r['final'][split][key] for r in record['runs']]))
                              for key in ('cross_entropy', 'token_accuracy', 'exact_accuracy')} for split in splits}
    record['source_hashes'] = {name: digest_bytes(path.read_bytes()) for name, path in (
        ('model.py', HERE / 'model.py'), ('recreate.py', HERE / 'recreate.py'),
        ('test_model.py', HERE / 'test_model.py'), ('test_recreate.py', HERE / 'test_recreate.py'),
        ('PROTOCOL.md', HERE / 'PROTOCOL.md'), ('adam.py', ADAM_PATH))}
    return record


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', action='store_true')
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    record = run()
    if args.output:
        (HERE / 'results.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        metadata = {'elapsed_wall_seconds': time.monotonic() - started, 'python': platform.python_version(),
                    'numpy': np.__version__, 'architecture': platform.machine(), 'host': platform.node(),
                    'device': 'CPU', 'updates': 1800, 'training_examples': 57600, 'training_target_tokens': 230400,
                    'OPENBLAS_NUM_THREADS': os.environ['OPENBLAS_NUM_THREADS'], 'OMP_NUM_THREADS': os.environ['OMP_NUM_THREADS']}
        (HERE / 'run_metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    else:
        if record != json.loads((HERE / 'results.json').read_text()):
            raise SystemExit('deterministic evidence mismatch')
    print('Transformer mechanism recreation: 3 seeds, 1800 updates, 256 unique sources')
    for run_record in record['runs']:
        m = run_record['final']['test']
        print(f"seed {run_record['seed']}: test CE={m['cross_entropy']:.6f}; greedy token={m['token_accuracy']:.6f}; exact={m['exact_accuracy']:.6f}")
    print('Saved deterministic evidence matches.' if args.check else 'Saved deterministic evidence and runtime metadata.')


if __name__ == '__main__':
    main()
