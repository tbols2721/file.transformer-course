"""Numerical, snippet-output and navigation checks for the Chapter 5 bridge."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

import sequence_memory as sm

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = ROOT / 'tutorial/05_sequences_before_transformers.md'


def test_conditional_product_boundaries():
    assert sm.conditional_product([0.5, 0.4, 0.8]) == pytest.approx(0.16)
    assert sm.conditional_product([0.5, 0.4, 0.2]) == pytest.approx(0.04)
    assert sm.conditional_product([]) == 1
    assert sm.conditional_product([0, 0.8]) == 0
    assert sm.conditional_product([1, 1]) == 1
    for p in (-0.1, 1.1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            sm.conditional_product([p])


def test_two_recurrent_steps_against_torch_and_changed_input():
    # Torch's two biases sum to the single bias in the text.
    cell = torch.nn.RNNCell(2, 2).double()
    W_x = np.array([[0.5, -0.5], [1., 0.]])
    W_h = np.eye(2) * 0.5
    with torch.no_grad():
        cell.weight_ih.copy_(torch.from_numpy(W_x))
        cell.weight_hh.copy_(torch.from_numpy(W_h))
        cell.bias_ih.zero_()
        cell.bias_hh.zero_()
    h = np.zeros(2)
    ht = torch.zeros(2, dtype=torch.float64)
    for x in (np.array([1., 0.]), np.array([0., 1.])):
        z, h = sm.rnn_step(x, h, W_x, W_h, np.zeros(2))
        ht = cell(torch.from_numpy(x), ht)
        np.testing.assert_allclose(h, ht.detach().numpy(), atol=1e-14, rtol=0)
    np.testing.assert_allclose(h, [-0.26263955, 0.36339948], atol=1e-8)
    _, h1 = sm.rnn_step([1, 0], [0, 0], W_x, W_h, [0, 0])
    z2, changed = sm.rnn_step([1, 0], h1, W_x, W_h, [0, 0])
    np.testing.assert_allclose(z2, [0.7310585786300049, 1.3807970779778824], atol=1e-14)
    np.testing.assert_allclose(changed, [0.62371255, 0.88112963], atol=1e-8)
    # Zero recurrent weights erase dependence on the preceding state.
    for previous in ([0, 0], [0.9, -0.7]):
        _, actual = sm.rnn_step([0, 1], previous, W_x, np.zeros((2, 2)), [0, 0])
        np.testing.assert_allclose(actual, np.tanh([-0.5, 0]), atol=1e-14)


def test_rnn_unequal_dimensions_and_bad_shapes():
    z, h = sm.rnn_step([1, 2, 3], [0, 0], [[1, 0, 0], [0, 1, 0]], np.eye(2), [0, 0])
    np.testing.assert_allclose(z, [1, 2])
    assert h.shape == (2,)
    with pytest.raises(ValueError):
        sm.rnn_step([1, 2], [0, 0], np.eye(2), np.eye(2), [[0], [0]])
    with pytest.raises(ValueError):
        sm.rnn_step([float('nan')], [0], [[1]], [[1]], [0])


def test_lstm_against_torch_with_correct_packed_order():
    cell = torch.nn.LSTMCell(1, 1).double()
    with torch.no_grad():
        # PyTorch uses i/f/g/o, unlike the demo's f/i/o/g.
        cell.weight_ih.copy_(torch.tensor([[0.], [math.log(3)], [math.atanh(0.4)], [math.log(4)]], dtype=torch.float64))
        cell.weight_hh.zero_()
        cell.bias_ih.zero_()
        cell.bias_hh.zero_()
    ht, ct = cell(torch.tensor([1.], dtype=torch.float64), (torch.tensor([0.2], dtype=torch.float64), torch.tensor([0.8], dtype=torch.float64)))
    c, h = sm.lstm_update([0.8], [0.75], [0.5], [0.8], [0.4])
    np.testing.assert_allclose(c, ct.detach().numpy(), atol=1e-14)
    np.testing.assert_allclose(h, ht.detach().numpy(), atol=1e-14)
    np.testing.assert_allclose(h, [0.531229416], atol=1e-9)
    changed_c, changed_h = sm.lstm_update([0.8], [0.75], [0.5], [0.8], [-0.4])
    np.testing.assert_allclose(changed_c, [0.4], atol=1e-14)
    np.testing.assert_allclose(changed_h, [0.30395916980417995], atol=1e-14)


def test_lstm_boundaries_retention_and_cell_not_hidden():
    c, h = sm.lstm_update([0.8], [1], [0], [0], [0.4])
    np.testing.assert_array_equal(c, [0.8])
    np.testing.assert_array_equal(h, [0])
    c, h = sm.lstm_update([0.8], [0], [1], [1], [-0.4])
    np.testing.assert_array_equal(c, [-0.4])
    np.testing.assert_allclose(h, np.tanh([-0.4]))
    c, h = sm.lstm_update([0], [0.5], [0.5], [0.5], [0])
    np.testing.assert_array_equal(c, [0])
    np.testing.assert_array_equal(h, [0])
    # Multiple writes can yield a cell above one, while the hidden stays bounded.
    c, h = sm.lstm_update([2], [0.9], [0.9], [0.9], [0.9])
    assert c[0] > 1 and 0 < h[0] < 1
    for f in (0.5, 0.99, 1.):
        c = np.array([0.8])
        for _ in range(20):
            c, _ = sm.lstm_update(c, [f], [0], [1], [0])
        np.testing.assert_allclose(c, [0.8 * f**20], atol=1e-14)
    with pytest.raises(ValueError):
        sm.lstm_update([0], [1.1], [0], [0], [0])
    with pytest.raises(ValueError):
        sm.lstm_update([0, 0], [0.5], [0.5], [0.5], [0])


def test_displayed_python_and_outputs_match_demo():
    text = CHAPTER.read_text().split('## 5.4 ', 1)[1].split('## 5.7 ', 1)[0]
    pairs = re.findall(r'```python\n(.*?)\n```.*?```text\n(.*?)\n```', text, re.S)
    assert len(pairs) == 4
    observed = []
    for source, expected in pairs:
        result = subprocess.run([sys.executable, '-c', source], text=True, capture_output=True, check=True)
        assert result.stdout == expected + '\n'
        observed.append(result.stdout)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sm.main()
    assert ''.join(observed) == out.getvalue()


def test_chapter_preserves_headings_and_outside_scope():
    baseline = json.loads((ROOT / 'code/fixtures/sequence_memory_navigation.json').read_text())
    after = CHAPTER.read_text()
    assert re.findall(r'^#{1,6} .+', after, re.M) == baseline['headings']
    assert hashlib.sha256(after.split('## 5.4 ')[0].encode()).hexdigest() == baseline['prefix_sha256']
    suffix = after.split('## 5.7 ')[1]
    # Restore only the explicitly authorized integration sentence for baseline hashing.
    for change in baseline['authorized_suffix_changes']:
        assert suffix.count(change['after']) == 1 and change['before'] not in suffix
        suffix = suffix.replace(change['after'], change['before'], 1)
    assert hashlib.sha256(suffix.encode()).hexdigest() == baseline['suffix_sha256']


def test_practice_solutions_are_separate_from_lesson_and_demo():
    chapter = CHAPTER.read_text()
    solutions = (ROOT / 'tutorial/solutions/05_sequence_memory.md').read_text()
    assert chapter.count('solutions/05_sequence_memory.md#') == 3
    assert '0.303959' not in chapter and '0.623713' not in chapter
    assert '0.303959' in solutions and '0.623713' in solutions
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sm.main()
    assert '0.303959' not in out.getvalue() and '0.623713' not in out.getvalue()
