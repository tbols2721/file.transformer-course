"""Review frozen data roles, arithmetic, first repair, and exact numerical replay."""
from collections import Counter
import datetime
import difflib
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import training as t
import record_demo


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_metrics(sources, targets, predictor):
    exact = correct = total = 0
    for source, target in zip(sources, targets):
        prediction = predictor(source)
        exact += int(prediction == target)
        correct += sum(int(a == b) for a, b in zip(prediction, target))
        total += len(target)
    return dict(exact=exact, examples=len(sources), token_matches=correct, reference_tokens=total)


def audit():
    saved_path = HERE / 'demo_results.json'
    before_hash = sha(saved_path)
    saved = json.loads(saved_path.read_text())
    preflight = json.loads((HERE / 'demo_preflight.json').read_text())
    first = json.loads((HERE / 'demo_execution_history/first_preflight.json').read_text())
    assert preflight['source_sha256'] == saved['source_sha256']
    for name, expected in saved['source_sha256'].items():
        assert sha(HERE / name) == expected, ('saved source drift', name)
    first_runner = (HERE / 'demo_execution_history/record_demo_first.py').read_text()
    current_runner = (HERE / 'record_demo.py').read_text()
    old = 'correct+=sum(a==b for a,b in zip(predicted,reference));total+=len(reference)'
    new = 'correct+=int(sum(a==b for a,b in zip(predicted,reference)));total+=len(reference)'
    assert first_runner.replace(old, new) == current_runner
    assert hashlib.sha256(first_runner.encode()).hexdigest() == first['source_sha256']['record_demo.py']
    assert [name for name in first['source_sha256']
            if first['source_sha256'][name] != saved['source_sha256'][name]] == ['record_demo.py']
    population = [tokens for length in (2, 3, 4)
                  for tokens in itertools.product(range(3, 7), repeat=length)]
    identities = np.random.default_rng(1701).permutation(336)
    roles = {}
    offset = 0
    for role, count in [('train', 64), ('validation', 24), ('test', 24)]:
        expected_ids = identities[offset:offset + count].tolist()
        assert saved['identities'][role] == expected_ids
        sources = [list(population[index]) for index in expected_ids]
        targets = [source[::-1] + [2] for source in sources]
        roles[role] = dict(sources=sources, targets=targets, identities=expected_ids)
        assert len(set(expected_ids)) == count
        offset += count
    assert len(set(sum([row['identities'] for row in roles.values()], []))) == 112
    target_counts = Counter(tuple(target) for target in roles['train']['targets'])
    constant = min(target_counts, key=lambda tokens: (-target_counts[tokens], tokens))
    assert saved['constant_target'] == dict(tokens=list(constant), training_count=target_counts[constant])
    for role, data in roles.items():
        expected_constant = fixed_metrics(data['sources'], data['targets'], lambda source: list(constant))
        expected_copy = fixed_metrics(data['sources'], data['targets'], lambda source: source + [2])
        assert saved['baselines'][role] == dict(constant=expected_constant, unchanged=expected_copy)
        selected = sum(map(len, data['targets']))
        metric = saved['final_teacher_forced'][role]
        assert metric['selected_tokens'] == selected
        assert metric['token_accuracy'] == metric['correct_tokens'] / selected
        generated = saved['generated'][role]
        assert generated['reference_tokens'] == selected and generated['examples'] == len(data['sources'])
    sampler = np.random.default_rng(702)
    assert saved['updates'] == 120 and len(saved['trace']) == 120
    for step, trace in enumerate(saved['trace'], 1):
        indices = sampler.choice(64, 8, replace=False).tolist()
        assert trace['indices'] == indices and len(set(indices)) == 8
        assert trace['step'] == step
        assert trace['selected_tokens'] == sum(len(roles['train']['targets'][i]) for i in indices)
        rate = 16 ** -.5 * min(step ** -.5, step * 20 ** -1.5)
        assert trace['rate'] == rate and np.isfinite([trace['loss'], trace['gradient_norm']]).all()
    # Runtime access observations bind the interpretation to the actual runner.
    events = []
    complete = False
    original_evaluate = t.evaluate_teacher_forced
    original_train = t.train_fixed
    def tracked_evaluate(parameters, config, data):
        assert complete or data['role'] == 'train', 'held-out metric before final checkpoint'
        events.append(dict(kind='teacher_forced', role=data['role'], training_complete=complete))
        return original_evaluate(parameters, config, data)
    def tracked_train(config, data, *args, **kwargs):
        nonlocal complete
        assert data['role'] == 'train'
        events.append(dict(kind='training_begin', role=data['role']))
        output = original_train(config, data, *args, **kwargs)
        assert output[1]['step'] == 120
        complete = True
        events.append(dict(kind='training_end', update=output[1]['step']))
        return output
    t.evaluate_teacher_forced = tracked_evaluate
    t.train_fixed = tracked_train
    try:
        replay = record_demo.observe()
    finally:
        t.evaluate_teacher_forced = original_evaluate
        t.train_fixed = original_train
    compared = ['config', 'identities', 'initial_train_teacher_forced', 'final_teacher_forced',
                'generated', 'constant_target', 'baselines', 'rotated_test_source',
                'trace', 'updates', 'parameter_sha256', 'parameter_inventory']
    for key in compared:
        assert replay[key] == saved[key], ('exact numerical replay', key)
    assert sha(saved_path) == before_hash, 'principal evidence changed during reviewer replay'
    return dict(schema='independent_transformer_notebook_frozen_review_v1', passed=True,
                reviewed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                runtime=dict(executable=sys.executable, prefix=sys.prefix,
                             python=sys.version.split()[0], numpy=np.__version__),
                reviewer_script_sha256=sha(Path(__file__)), demo_results_sha256=before_hash,
                source_sha256=saved['source_sha256'], exact_replay_keys=compared,
                first_repair='Only Python int conversion around baseline token-match count; all model/data/protocol sources unchanged.',
                first_attempt_evidence=dict(preflight_and_runner_retained=True,
                    numerical_results_retained=False,
                    interpretation='Source comparison verifies preservation of numerical code. Exact replay compares the first successfully retained full demo_results record; unavailable first-attempt numerical values were not independently recovered or compared.'),
                actual_metric_access_events=events,
                selected_tokens={role:sum(map(len, data['targets'])) for role,data in roles.items()},
                train_constant=dict(tokens=list(constant), training_count=target_counts[constant]),
                test_observation=dict(teacher_forced=saved['final_teacher_forced']['test'],
                                      generated=saved['generated']['test'], baselines=saved['baselines']['test']),
                limits='Exact frozen numerical replay and role/arithmetic audit; poor generated reversal remains the observed outcome; no hyperparameter repair, general task success, timing benchmark, or controlled paper-versus-notebook comparison.')


if __name__ == '__main__':
    result = audit()
    path = Path(__file__).with_suffix('.json')
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=True, selected_tokens=result['selected_tokens'],
                         exact_replay_keys=len(result['exact_replay_keys']), result=str(path)), indent=2))
