"""Independent finite challenges for capstone assembly and grader sensitivity.

This executes extracted visible definitions, as supplemental numerical checks.
The separate retained real-kernel receipts establish full notebook execution.
"""
import ast
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import types

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from execute_notebooks import source_digest
import nbformat


def definitions():
    scope = dict(np=np, math=math, itertools=itertools, copy=copy, json=json,
                 hashlib=hashlib, types=types)
    for path in sorted(HERE.glob('[0-9][0-9]_*.ipynb'))[:11]:
        notebook = nbformat.read(path, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == 'code' and cell.metadata.get('exports'):
                exec(compile(cell.source, f'{path.name}:{cell.id}', 'exec'), scope)
        if path.name.startswith('05'):
            scope['r'] = types.SimpleNamespace(**{name:value for name,value in scope.items()
                                                if callable(value)})
        if path.name.startswith('07'):
            scope['b'] = types.SimpleNamespace(**{name:scope[name] for name in
                ['model_backward','token_cross_entropy','loss_and_grad']})
    scope.update(reference_forward=scope['forward'], reference_encoder=scope['encoder_layer_forward'],
                 reference_decoder=scope['decoder_layer_forward'], reference_backward=scope['model_backward'],
                 PAD=0, BOS=1, EOS=2)
    notebook = nbformat.read(HERE / '11_reconstruction_capstone_and_controls.ipynb', as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            tree = ast.parse(cell.source)
            selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            if selected:
                exec(compile(ast.Module(body=selected, type_ignores=[]), cell.id, 'exec'), scope)
    return notebook, scope


def audit():
    notebook, s = definitions()
    current_source = source_digest(notebook)
    slots = ['learner_encoder', 'learner_decoder', 'learner_forward',
             'learner_reverse_encoder', 'learner_reverse_decoder', 'learner_backward']
    assigned = {}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            for node in ast.parse(cell.source).body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in slots:
                            assert isinstance(node.value, ast.Constant) and node.value.value is None
                            assigned[target.id] = None
    assert set(assigned) == set(slots)
    layer_results = {}
    for name, kind, reverse in [('worked_encoder','encoder',False), ('worked_decoder','decoder',False),
                               ('worked_reverse_encoder','encoder',True), ('worked_reverse_decoder','decoder',True)]:
        layer_results[name] = s['grade_layer'](s[name], kind, reverse)
    forward_results = s['grade_forward'](s['worked_forward'])
    reverse_results = s['grade_reverse'](s['worked_forward'], s['worked_backward'])
    rejection = {}
    for name in ['broken_source_independent', 'broken_noncausal', 'broken_unshifted']:
        try:
            s['grade_forward'](s[name])
        except (AssertionError, ValueError) as error:
            rejection[name] = dict(type=type(error).__name__, reason=str(error).strip()[:1000])
        else:
            raise AssertionError('bad assembly accepted: ' + name)
    try:
        s['grade_reverse'](s['worked_forward'], s['broken_zero_backward'])
    except AssertionError as error:
        rejection['broken_zero_backward'] = dict(type=type(error).__name__, reason=str(error).strip()[:1000])
    else:
        raise AssertionError('zero backward accepted')
    # Additional reviewer fault: replace the actual += merge with an overwrite.
    cell = next(c for c in notebook.cells if c.cell_type=='code' and 'def worked_backward(' in c.source)
    tree = ast.parse(cell.source)
    class OverwriteMemory(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            node.name = 'reviewer_overwrite_memory'
            return self.generic_visit(node)
        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name) and node.target.id == 'memory':
                return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)
            return node
    damaged = ast.fix_missing_locations(OverwriteMemory().visit(tree))
    exec(compile(damaged, 'reviewer_memory_fault', 'exec'), s)
    try:
        s['grade_reverse'](s['worked_forward'], s['reviewer_overwrite_memory'])
    except AssertionError as error:
        rejection['reviewer_overwrite_memory'] = dict(type=type(error).__name__, reason=str(error).strip()[:1000])
    else:
        raise AssertionError('missing shared-memory route accepted')
    # Test beyond the grader's declared depth2/6 and width4 fixtures.
    config = s['make_config'](d_model=6, heads=3, d_ff=9, layers=3, dropout=.2,
                              tie_embeddings=True, shared_vocab=True)
    params = s['initialize'](config, 318)
    source = np.array([[3, 4, 6, 3, 0]])
    decoder = np.array([[1, 3, 4, 3, 5, 0]])
    sk = np.array([[True, True, False, True, False]])
    dk = np.array([[True, True, False, True, True, False]])
    upstream = np.random.default_rng(817).normal(size=(1, 6, 7))
    def objective(parameters):
        logits, _ = s['worked_forward'](source, decoder, parameters, config, sk, dk,
                                        training=True, rng=np.random.default_rng(555))
        return float(np.sum(logits * upstream))
    logits, cache = s['worked_forward'](source, decoder, params, config, sk, dk,
                                       training=True, rng=np.random.default_rng(555))
    expected, _ = s['reference_forward'](source, decoder, params, config, sk, dk,
                                        training=True, rng=np.random.default_rng(555))
    np.testing.assert_array_equal(logits, expected)
    gradient = s['worked_backward'](upstream, cache, params, config)
    coordinates = []
    for name in sorted(params):
        plus = {key:value.copy() for key,value in params.items()}
        minus = {key:value.copy() for key,value in params.items()}
        plus[name].flat[0] += 1e-6
        minus[name].flat[0] -= 1e-6
        numerical = (objective(plus) - objective(minus)) / 2e-6
        error = abs(numerical - gradient[name].flat[0])
        assert error < 2e-6, (name, error)
        coordinates.append(dict(name=name, analytic=float(gradient[name].flat[0]),
                                numerical=numerical, absolute_error=float(error)))
    assert source_digest(nbformat.read(HERE/'11_reconstruction_capstone_and_controls.ipynb',as_version=4)) == current_source
    return dict(schema='independent_transformer_capstone_review_v1', passed=True,
                capstone_source_sha256=current_source,
                reviewer_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                runtime=dict(python=sys.version.split()[0], numpy=np.__version__, prefix=sys.prefix),
                default_learner_slots=assigned, layer_results=layer_results,
                forward_results=forward_results, reverse_results=reverse_results,
                rejected_faults=rejection, extra_fixture=dict(config=config, source_shape=list(source.shape),
                    decoder_shape=list(decoder.shape), hidden_keys=True, fixed_training_dropout=True,
                    coordinate_samples=coordinates),
                limits='Supplemental extracted-definition numerical execution; separate real-kernel receipts cover full notebook. Finite acceptance is not proof of independent reconstruction, all inputs, or learner mastery.')


if __name__ == '__main__':
    result = audit()
    path = Path(__file__).with_suffix('.json')
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True, rejected_faults=list(result['rejected_faults']),
                         extra_coordinate_samples=len(result['extra_fixture']['coordinate_samples']),
                         maximum_absolute_error=max(row['absolute_error'] for row in result['extra_fixture']['coordinate_samples']),
                         result=str(path)), indent=2))
