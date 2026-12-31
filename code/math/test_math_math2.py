"""Every printed example plus independent identities, boundaries, and gradients."""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pytest

PATH = Path(__file__).with_name('math2.py')
spec = importlib.util.spec_from_file_location('math2', PATH)
math2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(math2)

# Independently supplied hand answers, not snapshots of executed output.
EXPECTED = {
    'vectors': ('column', [[2], [-1], [3]]),
    'arithmetic': ('w', [-1, -4, 5]),
    'span': ('z', [2, -1, 1]),
    'dot': ('score', 12),
    'norms': ('unit', [.6, -.8]),
    'normalization': ('ln', [-1, 1]),
    'projection': ('r', [2.8, -1.4]),
    'matrices': ('A', [[1, 2, 0], [-1, 0, 3]]),
    'matvec': ('y', [0, 10]),
    'matmul': ('C', [[1, 2], [-2, -2]]),
    'transpose': ('A', [[1, 2, 3], [4, 5, 6]]),
    'identity': ('P', [[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
    'inverse': ('B', [[7, -2], [-3, 1]]),
    'elimination': ('M', [[1, 1, 1, 6], [0, 1, -1, -1], [0, 0, -1, -3]]),
    'spaces_rank': ('n', [-1, -1, 1]),
    'basis': ('c', [3, 2]),
    'change_basis': ('C', [[3, 0], [0, 1]]),
    'orthogonal_qr': ('u2', [.5, -.5, 1]),
    'determinant': ('S', [[0, 3], [2, 1]]),
    'eigen': ('x', np.array([41, 40])/np.sqrt(3281)),
    'symmetric': ('D', [[3, 0], [0, 1]]),
    'svd': ('v', np.array([1, 1])/np.sqrt(2)),
    'low_rank': ('Ar', [[5, 0, 0], [0, 0, 0], [0, 0, 0]]),
    'pca': ('C', [[2, 2], [-2, -2], [1, -1], [-1, 1]]),
    'outer': ('A', [[3, -1, 2], [6, -2, 4]]),
    'batches': ('Y', [[[12, 2], [18, 8]], [[24, 14], [30, 20]]]),
    'contractions': ('O', [[1.3395230986533138, 1.320953802693372],
                           [.660476901346686, 2.6790461973066275]]),
    'calculus': ('dW', [[6, 8], [-3, -4]]),
    'conditioning': ('changed', [1, 1]),
    'precision': ('recovered', 1),
}

@pytest.mark.parametrize('name', math2.SNIPPETS)
def test_every_item(name):
    env, transcript = math2.run_item(name)
    key, expected = EXPECTED[name]
    np.testing.assert_allclose(env[key], expected, rtol=1e-12, atol=1e-12)
    assert transcript.strip()


def test_projection_normalization_and_zero_boundaries():
    e, _ = math2.run_item('projection')
    np.testing.assert_allclose(e['a']@e['r'], 0, atol=1e-14)
    np.testing.assert_allclose(e['r']@e['r'], 49/5)
    P = np.outer(e['a'], e['a'])/(e['a']@e['a'])
    np.testing.assert_allclose(P@P, P)
    np.testing.assert_allclose(P.T, P)
    x = np.array([1., 3.])
    for eps in (0, .1, 1):
        v = np.mean((x-x.mean())**2)
        ln = (x-x.mean())/np.sqrt(v+eps)
        rms = x/np.sqrt(np.mean(x*x)+eps)
        np.testing.assert_allclose(ln@ln, len(x)*v/(v+eps))
        np.testing.assert_allclose(rms@rms, len(x)*np.mean(x*x)/(np.mean(x*x)+eps))
    constant = np.ones(3)
    np.testing.assert_array_equal((constant-constant.mean())/np.sqrt(1e-5), 0)


def test_maps_rank_and_decompositions():
    e, _ = math2.run_item('matmul')
    slow = [[sum(e['A'][i,k]*e['B'][k,j] for k in range(3))
             for j in range(2)] for i in range(2)]
    np.testing.assert_array_equal(e['C'], slow)
    e, _ = math2.run_item('inverse')
    np.testing.assert_allclose(e['A']@e['B'], np.eye(2))
    np.testing.assert_allclose(e['B']@e['A'], np.eye(2))
    e, _ = math2.run_item('spaces_rank')
    np.testing.assert_array_equal(e['A']@e['n'], [0, 0])
    e, _ = math2.run_item('orthogonal_qr')
    np.testing.assert_allclose(e['Q']@e['R'], e['A'], atol=1e-14)
    np.testing.assert_allclose(e['Q'].T@e['Q'], np.eye(2), atol=1e-14)
    assert not np.allclose(e['Q']@e['Q'].T, np.eye(3))
    e, _ = math2.run_item('svd')
    U, s, Vt = np.linalg.svd(e['A'], full_matrices=False)
    np.testing.assert_allclose((U*s)@Vt, e['A'], atol=1e-14)
    np.testing.assert_allclose(s, [2, 0], atol=1e-14)
    theta = np.linalg.pinv(e['A'])@np.array([2, 4, 5])
    np.testing.assert_allclose(np.sum((np.array([2, 4, 5])-e['A']@theta)**2), 27)


def test_attention_against_loops_and_permutations():
    e, _ = math2.run_item('contractions')
    Q, K, V = (e[k] for k in ('Q', 'K', 'V'))
    scores = np.array([[sum(q*k for q,k in zip(qrow,krow))/np.sqrt(2)
                        for krow in K] for qrow in Q])
    weights = np.exp(scores)/np.exp(scores).sum(1, keepdims=True)
    reference = np.array([[sum(weights[i,j]*V[j,v] for j in range(2))
                           for v in range(2)] for i in range(2)])
    np.testing.assert_allclose(e['O'], reference)
    # The prose names the score matrix L and the key count S; the snippet must agree.
    np.testing.assert_allclose(e['L'], scores)
    assert 'S' not in e
    np.testing.assert_allclose(e['A'].sum(1), 1)
    assert not np.allclose(e['A']@e['A'], e['A'])
    P = np.eye(2)[[1,0]]
    shuffled = (P@Q)@(P@K).T/np.sqrt(2)
    shuffled = np.exp(shuffled)/np.exp(shuffled).sum(1,keepdims=True)
    np.testing.assert_allclose(shuffled@(P@V), P@reference)
    # Rank is not preserved by nonlinear softmax.
    L = np.array([[0.,0.],[0.,1.]])
    A = np.exp(L)/np.exp(L).sum(1,keepdims=True)
    assert np.linalg.matrix_rank(L) == 1
    assert np.linalg.matrix_rank(A) == 2


def test_broadcast_kronecker_and_transpose_controls():
    e, _ = math2.run_item('batches')
    X, W, b = e['X'], e['W'], e['b']
    reference = np.empty((2,2,2), dtype=int)
    for batch in range(2):
        for token in range(2):
            for out in range(2):
                reference[batch,token,out] = sum(X[batch,token,f]*W[f,out] for f in range(3))+b[out]
    np.testing.assert_array_equal(reference, e['Y'])
    np.testing.assert_array_equal(np.kron(np.eye(2, dtype=int), W.T)@X[0].ravel(),
                                  (X[0]@W).ravel())
    A = np.arange(1,7).reshape(2,3)
    assert not np.array_equal(A.T, A.reshape(3,2))
    with pytest.raises(ValueError):
        np.ones((2,3))+np.ones(2)


def test_gradients_against_autograd_and_finite_difference():
    import torch
    torch.set_num_threads(4)
    e, _ = math2.run_item('calculus')
    W = torch.tensor(e['W'], requires_grad=True, dtype=torch.float64)
    x = torch.tensor(e['x'], requires_grad=True, dtype=torch.float64)
    g = torch.tensor(e['g'], dtype=torch.float64)
    (g@(W@x)).backward()
    np.testing.assert_allclose(W.grad.numpy(), e['dW'])
    np.testing.assert_allclose(x.grad.numpy(), e['dx'])
    np.testing.assert_allclose(e['fd'], e['dW'][0,1], atol=1e-9)
    rng = np.random.default_rng(0)
    Q = torch.tensor(rng.normal(size=(2,3)), requires_grad=True, dtype=torch.float64)
    K = torch.tensor(rng.normal(size=(4,3)), requires_grad=True, dtype=torch.float64)
    V = torch.tensor(rng.normal(size=(4,2)), requires_grad=True, dtype=torch.float64)
    S = Q@K.T/np.sqrt(3)
    A = S.softmax(-1)
    O = A@V
    G = torch.tensor(rng.normal(size=(2,2)), dtype=torch.float64)
    (O*G).sum().backward()
    q,k,v,a,g = [t.detach().numpy() for t in (Q,K,V,A,G)]
    da = g@v.T
    ds = a*(da-(da*a).sum(-1,keepdims=True))
    np.testing.assert_allclose(Q.grad.numpy(), ds@k/np.sqrt(3), atol=1e-12)
    np.testing.assert_allclose(K.grad.numpy(), ds.T@q/np.sqrt(3), atol=1e-12)
    np.testing.assert_allclose(V.grad.numpy(), a.T@g, atol=1e-12)


def test_pca_sensitivity_and_additional_hand_arithmetic():
    e, _ = math2.run_item('pca')
    np.testing.assert_allclose(np.sum((e['X']-e['reconstructed'])**2), 4)
    np.testing.assert_allclose(e['C'].T@e['C'], [[10,6],[6,10]])
    np.testing.assert_allclose(np.linalg.svd(e['C'],compute_uv=False), [4,2])
    # Frozen held-out transform, including training mean.
    new = np.array([4.,2.])
    recon = e['mean']+((new-e['mean'])@e['v'])*e['v']
    np.testing.assert_allclose(recon, [3,3])
    e, _ = math2.run_item('conditioning')
    np.testing.assert_allclose(e['changed']-e['x'], [0,1])
    assert np.sum(e['s'] > 1e-4*e['s'][0]) == 1
    np.testing.assert_allclose(np.linalg.cond(e['A'].T@e['A']), 1e10)
    assert (np.float32(2**24)+np.float32(1))-np.float32(2**24) == 0
    assert (np.float64(2**24)+1)-np.float64(2**24) == 1
    # Additional numeric answers and intermediate arithmetic in the text.
    np.testing.assert_array_equal(-np.array([1,-2,2]), [-1,2,-2])
    assert 2-2+3*2**2 == 12
    assert np.dot([1,3],[1,1]) == np.dot([2,2],[1,1]) == 4
    assert np.dot([3,4],[8,0]) == 24
    assert np.dot([1,2],[2,-1]) == 0
    np.testing.assert_allclose(np.array([[1,2,0],[-1,0,3]])@[-2,1,-2/3], [0,0], atol=1e-14)
    A = np.array([[2,1],[1,2]])
    x = np.array([1,0])
    for answer in ([2,1],[5,4],[14,13],[41,40]):
        x = A@x
        np.testing.assert_array_equal(x, answer)
    assert x@x == 3281 and x@A@x == 9842
    np.testing.assert_array_equal(A@np.array([4,2]), [10,8])
    np.testing.assert_array_equal(A@A@np.array([4,2]), [28,26])
    np.testing.assert_array_equal(np.array([[1,2,1],[2,4,2]])@np.array([4-2*2-3,2,3]), [4,8])
    np.testing.assert_allclose(np.linalg.svd(np.diag([-3,2]),compute_uv=False), [3,2])
    assert np.linalg.norm(np.diag([0,0,1]), 'fro')**2 == 1


def test_cli_and_textbook_snippets():
    result = subprocess.run([sys.executable, '-B', str(PATH), '--item', 'matvec'],
                            check=True, capture_output=True, text=True)
    assert result.stdout == '[matvec]\n[0, 10] [0, 10]\n'
    chapter = math2.ROOT/'tutorial/00_math_foundations_2_linear_algebra.md'
    text = chapter.read_text()
    assert text.count('<details><summary>Solutions</summary>') == len(math2.SNIPPETS)
    assert text.count('**Definition.**') == len(math2.SNIPPETS)
    blocks = re.findall(r'```python\n(.*?)\n```', text, flags=re.S)
    assert blocks == list(math2.SNIPPETS.values())
    for name, snippet in math2.SNIPPETS.items():
        assert f'<a id="{name}"></a>' in text
        _, output = math2.run_item(name)
        assert f'```text\n{output.rstrip()}\n```' in text


def test_opening_coordinate_conventions_shapes_and_transfer_answers():
    """Check the new hand answers and the failures that shapes cannot detect."""
    e, _ = math2.run_item('vectors')
    x = e['x']
    assert x.shape == (3,)
    assert e['column'].shape == (3, 1) and e['row'].shape == (1, 3)
    np.testing.assert_array_equal(e['column'].ravel(), x)
    np.testing.assert_array_equal(e['row'].ravel(), x)
    assert x[1] == -1
    np.testing.assert_array_equal(x[[1, 0, 2]], [-1, 2, 3])
    np.testing.assert_array_equal(np.array([4, 0, -2])[[1, 0, 2]], [0, 4, -2])
    # Moving the origin leaves the endpoint difference unchanged.
    start, end, origin = np.array([1, 3, 2]), np.array([3, 2, 5]), np.array([4, -2, 1])
    np.testing.assert_array_equal(end-start, x)
    np.testing.assert_array_equal((end-origin)-(start-origin), x)
    assert sum([1, 3]) == sum([2, 2]) == 4
    assert not np.array_equal([1, 3], [2, 2])
    assert np.polynomial.polynomial.polyval(2, x) == 12
    assert np.polyval(x, 2) == 9

    e, _ = math2.run_item('arithmetic')
    u, v = e['u'], e['v']
    np.testing.assert_array_equal(2*u, [2, -4, 4])
    np.testing.assert_array_equal(-u, [-1, 2, -2])
    np.testing.assert_array_equal(-v, [-3, 0, 1])
    np.testing.assert_array_equal(u-u, [0, 0, 0])
    assert (u-u).shape == (3,)
    np.testing.assert_array_equal(2*v, [6, 0, -2])
    np.testing.assert_array_equal(u+2*v, [7, -2, 0])
    instrument = np.array([0, 3, -1])  # north, east, up
    correct, incorrect = u+instrument[[1, 0, 2]], u+instrument
    np.testing.assert_array_equal(correct, [4, -2, 1])
    np.testing.assert_array_equal(incorrect, [1, 1, 1])
    assert correct.shape == incorrect.shape == (3,)
    np.testing.assert_array_equal(.5*u, [.5, -1, 1])
    np.testing.assert_array_equal(.5*v, [1.5, 0, -.5])
    np.testing.assert_array_equal(.5*(u+v), [2, -1, .5])
    np.testing.assert_array_equal(.5*u+.5*v, [2, -1, .5])
    # A fraction greater than one lengthens a nonzero displacement.
    stretched = (3/2)*u
    np.testing.assert_array_equal(stretched, [1.5, -3, 3])
    assert np.linalg.norm(stretched) == pytest.approx(1.5*np.linalg.norm(u))
    assert np.linalg.norm(stretched) > np.linalg.norm(u)
    # The zero vector remains zero, without a normalized direction to preserve.
    zero = np.zeros_like(u)
    for scalar in (0, .5, 1.5, -1.5):
        np.testing.assert_array_equal(scalar*zero, [0, 0, 0])
    np.testing.assert_array_equal((u+v)-v, u)
    # Valid NumPy broadcasting is not the intended coordinate-vector sum.
    assert (u[:, None]+v).shape == (3, 3)
    np.testing.assert_array_equal(u[:, None]+v[:, None], (u+v)[:, None])
