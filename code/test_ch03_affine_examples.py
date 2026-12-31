"""Chapter 3 hand answers, independent controls, and publication preservation."""
import importlib.util
import json
import hashlib
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = ROOT / 'tutorial/03_neural_networks_from_zero.md'
BASE = 'e865343284672ff036e2ab49208b0f49fa12da88'
spec = importlib.util.spec_from_file_location('ch03_affine_examples', Path(__file__).with_name('03_affine_examples.py'))
examples = importlib.util.module_from_spec(spec)
spec.loader.exec_module(examples)

# Hand-calculated oracles, rather than copying program output at test time.
EXPECTED = {
    'neuron_z_a': [.25, .25],
    'changed_input_z_a': [-.75, 0],
    'changed_weight_z_a': [1, 1],
    'scalar_composition_x_s_y': [[-1, -1, -7], [0, 1, -1], [2, 5, 11]],
    'scalar_with_relu_y': [-4, -1, 11],
    'batch_z': [[.25, 3.5, -5], [1.75, -1, 4]],
    'batch_h': [[.25, 3.5, 0], [1.75, 0, 4]],
    'shapes_X_W_Z_H_stored_weight': [[2, 2], [2, 3], [2, 3], [2, 3], [3, 2]],
    'parameters': 9,
    'combined_W': [[-.5], [3.5]], 'combined_b': [-.5],
    'without_relu_y': [-5, 7], 'network_y': [-2.5, 6],
    'xor_hidden': [[0, 0], [0, 1], [1, 0], [0, 0]], 'xor_y': [0, 1, 1, 0],
    'practice_z': [[2.25, -2.5, 7]], 'practice_h': [[2.25, 0, 7]],
    'practice_y': [8.5], 'practice_without_relu_y': [11],
    'real_input_xor_y': [.5, 2], 'check1_z_a': [-1.75, 0],
    'check1_changed_weight_z_a': [1.25, 1.25],
}


@pytest.fixture(scope='module')
def worked():
    return examples.worked_examples()


@pytest.mark.parametrize('key', EXPECTED)
def test_displayed_hand_arithmetic(key, worked):
    np.testing.assert_allclose(worked[key], EXPECTED[key], atol=0, rtol=0)


def test_saved_receipt_and_cli_match_all_hand_answers():
    result = subprocess.run([sys.executable, str(ROOT/'code/03_affine_examples.py')],
                            capture_output=True, text=True, check=True)
    receipt = (ROOT/'runs/ch03_affine_to_xor/examples.txt').read_text()
    assert result.stdout == receipt
    intro = CHAPTER.read_text().split('## 3.5 ', 1)[0]
    assert '```text\n' + receipt + '```' in intro
    values = {key: json.loads(value) for key, value in
              (line.split(': ', 1) for line in result.stdout.splitlines())}
    assert values.keys() == EXPECTED.keys()
    for key in EXPECTED:
        np.testing.assert_allclose(values[key], EXPECTED[key], atol=0, rtol=0)


def test_batch_equals_independent_neuron_calculations():
    x = np.array([[2., -1.], [-1., 2.], [-2., 3.], [0., 0.]])
    w, b = examples.layer_parameters()
    # Loop over each example and output, independent of matrix multiplication.
    expected = [[sum(row[i]*w[i,j] for i in range(2)) + b[j]
                 for j in range(3)] for row in x]
    np.testing.assert_array_equal(examples.affine(x, w, b), expected)
    np.testing.assert_array_equal(examples.affine(x, w, b)[-1], b)
    assert examples.affine(x, w, b).shape == (4, 3)
    assert examples.affine(x[:1], w, b).shape == (1, 3)


def test_pytorch_linear_is_affine_and_stores_transposed_weights():
    w, b = examples.layer_parameters()
    layer = torch.nn.Linear(2, 3, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(w.T))
        layer.bias.copy_(torch.tensor(b))
        z = layer(torch.tensor([[2., -1.]], dtype=torch.float64))
    assert layer.weight.shape == (3, 2)
    assert layer.bias.shape == (3,)
    np.testing.assert_array_equal(z.numpy(), [[.25, 3.5, -5]])
    np.testing.assert_array_equal(torch.nn.ReLU()(z).numpy(), [[.25, 3.5, 0]])
    assert z[0, 2] < 0  # Linear did not silently activate.


def test_biased_composition_on_new_rectangular_maps():
    rng = np.random.default_rng(3)
    x = rng.integers(-3, 4, (7, 4))
    w1 = rng.integers(-3, 4, (4, 3))
    b1 = np.array([1, -2, 3])
    w2 = rng.integers(-3, 4, (3, 2))
    b2 = np.array([-4, 2])
    staged = examples.affine(examples.affine(x, w1, b1), w2, b2)
    combined = examples.affine(x, w1 @ w2, b1 @ w2 + b2)
    assert combined.shape == (7, 2)
    np.testing.assert_array_equal(staged, combined)
    # Negative control: dropping the transported first bias must fail.
    assert not np.array_equal(staged, examples.affine(x, w1 @ w2, b2))


def test_width_one_rank_bottleneck_survives_nonzero_bias():
    w1 = np.array([[1.], [2.]])
    w2 = np.array([[3., -1.]])
    b1 = np.array([5.])
    b2 = np.array([7., -4.])
    assert np.linalg.matrix_rank(w1 @ w2) == 1
    assert np.linalg.matrix_rank(np.eye(2)) == 2
    # Changes along a lost input direction cannot be restored by any offset.
    x = np.array([[0., 0.], [2., -1.]])
    y = examples.affine(examples.affine(x, w1, b1), w2, b2)
    np.testing.assert_array_equal(y[0], y[1])


@pytest.mark.parametrize('x,hidden,target', [
    ([0, 0], [0, 0], 0), ([0, 1], [0, 1], 1),
    ([1, 0], [1, 0], 1), ([1, 1], [0, 0], 0),
])
def test_each_binary_xor_case(x, hidden, target):
    h = examples.xor_features(np.array([x]))
    assert h.shape == (1, 2)
    np.testing.assert_array_equal(h, [hidden])
    assert h.sum() == target
    assert int(h.sum() >= .5) == target


def test_xor_impossibility_uses_the_same_sum_for_both_label_pairs():
    # Each row is the coefficient vector of (w1, w2, b) in a corner's score.
    corners = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
    negative_pair = corners[0] + corners[3]
    positive_pair = corners[1] + corners[2]
    np.testing.assert_array_equal(negative_pair, [1, 1, 2])
    np.testing.assert_array_equal(negative_pair, positive_pair)
    # Therefore the strict-negative and nonnegative requirements contradict.
    # Numerical parameter search would not prove impossibility for all weights.


def test_relu_boundary_unboundedness_and_xor_real_domain():
    np.testing.assert_array_equal(examples.relu(np.array([-1., 0., .25, 100.])), [0, 0, .25, 100])
    x = np.array([[.25, .75], [2., 0.], [-3., 4.]])
    np.testing.assert_array_equal(examples.xor_features(x).sum(1), [.5, 2, 7])


def test_later_sections_research_thread_and_navigation_are_preserved():
    record = json.loads((ROOT/'runs/ch03_affine_to_xor/preservation.json').read_text())
    assert record['base_commit'] == BASE
    current = CHAPTER.read_text()
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
    assert sha(current.split('## 3.1 ', 1)[0]) == record['prefix_sha256']
    assert sha(current.split('## 3.5 ', 1)[1].split('## ✅ Check yourself', 1)[0]) == record['later_sha256']
    assert re.findall(r'^#{1,6} .+$', current, re.M) == record['headings']
    assert current.rsplit('Next: ', 1)[1] == record['next']
    for old_item in record['checks_3_to_8']:
        assert old_item in current
    for target in record['links']:
        assert f']({target})' in current


def test_practice_answers_are_concealed_and_exporter_retains_eight_checks():
    text = CHAPTER.read_text()
    check_text = text.split('## ✅ Check yourself', 1)[1]
    questions = check_text.split('<details>', 1)[0]
    assert '-1.75' not in questions and '1.25' not in questions
    output_section = text.split('<details><summary>Executed arithmetic output', 1)[1].split('</details>', 1)[0]
    assert 'check1_z_a: [-1.75, 0.0]' in output_section
    assert '<details><summary>Explained answers to checks 1 and 2</summary>' in check_text
    assert text.count('<details>') == text.count('</details>') == 4
    spec = importlib.util.spec_from_file_location('ch03_anki', ROOT/'code/research/anki_export.py')
    anki = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = anki
    spec.loader.exec_module(anki)
    items = anki.check_yourself_items(text)
    assert len(items) == 8
    assert not any('Check 1.' in item or '<details>' in item for item in items)
