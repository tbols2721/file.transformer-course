"""CPU examples for Math Foundations 2. Each snippet is printed in the textbook.

Run from the repository root with OMP_NUM_THREADS=4 .venv/bin/python
code/math/math2.py --item dot. No downloads or GPU work.
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import platform
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SNIPPETS = {
'vectors': '''x = np.array([2, -1, 3])  # (3,), ordered features
column = x[:, None]  # (3,1)
row = x[None, :]  # (1,3)
print(x.tolist(), x.shape, column.shape, row.shape)
print(x[1], (lambda t: 2 - t + 3*t*t)(2))''',
'arithmetic': '''u = np.array([1, -2, 2])  # (3,)
v = np.array([3, 0, -1])  # (3,)
w = 2*u - v  # (3,)
print(w.tolist(), (u + v).tolist())''',
'span': '''u = np.array([1, 0, 1])  # (3,)
v = np.array([0, 1, 1])  # (3,)
z = 2*u - v  # (3,)
print(z.tolist(), bool(z[2] == z[0] + z[1]))''',
'dot': '''u = np.array([3., 4.])  # (2,)
v = np.array([4., 0.])  # (2,)
score = u @ v  # scalar
cosine = score / (np.linalg.norm(u)*np.linalg.norm(v))
print(score, cosine, (u*v).tolist())''',
'norms': '''x = np.array([3., -4.])  # (2,)
sizes = [np.linalg.norm(x, ord=p) for p in (1, 2, np.inf)]
unit = x / np.linalg.norm(x)  # (2,)
print(sizes, unit.tolist(), np.linalg.norm(unit))''',
'normalization': '''x = np.array([1., 3.])  # (2,), one token
centered = x - x.mean()  # (2,)
ln = centered / np.sqrt(np.mean(centered**2))  # (2,), epsilon=0
rms = x / np.sqrt(np.mean(x**2))  # (2,), epsilon=0
print(ln.tolist(), np.round(rms, 6).tolist())
print(round(np.linalg.norm(ln), 6), round(np.linalg.norm(rms), 6))''',
'projection': '''a = np.array([1., 2.])  # (2,)
y = np.array([4., 1.])  # (2,)
c = (a @ y)/(a @ a)
p = c*a  # (2,)
r = y-p  # (2,)
print(c, p.tolist(), np.round(r, 6).tolist())
print(round(a @ r, 6), round(r @ r, 6))''',
'matrices': '''A = np.array([[1, 2, 0], [-1, 0, 3]])  # (2,3)
u = np.array([2, -1, 4])  # (3,)
v = np.array([1, 0, 1])  # (3,)
print(A.shape, A[1, 2], A[:, 1].tolist())
print((A @ (u+v)).tolist(), (A@u + A@v).tolist())''',
'matvec': '''A = np.array([[1, 2, 0], [-1, 0, 3]])  # (2,3)
x = np.array([2, -1, 4])  # (3,)
y = A @ x  # (2,)
columns = sum(x[j]*A[:, j] for j in range(3))  # (2,)
print(y.tolist(), columns.tolist())''',
'matmul': '''A = np.array([[1, 2, 0], [0, 1, -1]])  # (2,3)
B = np.array([[1, 0], [0, 1], [2, 3]])  # (3,2)
C = A @ B  # (2,2)
print(C.tolist(), (B@A).tolist())
print(2*2*3*2, 2*2*(2*3-1))''',
'transpose': '''A = np.array([[1, 2, 3], [4, 5, 6]])  # (2,3)
x = np.array([1, 0, -1])  # (3,)
y = np.array([2, 3])  # (2,)
print(A.T.tolist(), A.reshape(3, 2).tolist())
print((A@x)@y, x@(A.T@y))''',
'identity': '''I = np.eye(3, dtype=int)  # (3,3)
x = np.array([2, -1, 4])  # (3,)
P = I[[2, 0, 1]]  # (3,3), reorder rows
print((I@x).tolist(), (P@x).tolist())
print((P.T@P).tolist(), np.diag([2, 3]).tolist())''',
'inverse': '''A = np.array([[1., 2.], [3., 7.]])  # (2,2)
B = np.array([[7., -2.], [-3., 1.]])  # (2,2)
b = np.array([5., 17.])  # (2,)
print((A@B).tolist(), (B@A).tolist())
print(np.linalg.solve(A, b).round(6).tolist())''',
'elimination': '''M = np.array([[1., 1., 1., 6.], [2., 3., 1., 11.], [1., -1., 2., 5.]])  # (3,4)
M[1] -= 2*M[0]; M[2] -= M[0]
M[2] += 2*M[1]
z = M[2, 3]/M[2, 2]
y = M[1, 3] + z
x = M[0, 3] - y - z
print(M.tolist(), [x, y, z])''',
'spaces_rank': '''A = np.array([[1, 0, 1], [0, 1, 1]])  # (2,3)
n = np.array([-1, -1, 1])  # (3,)
p = np.array([2, 3, 0])  # (3,)
print((A@n).tolist(), (A@(p+4*n)).tolist())
print(int(np.linalg.matrix_rank(A)), 3-int(np.linalg.matrix_rank(A)))''',
'basis': '''P = np.array([[1., 1.], [1., -1.]])  # (2,2)
x = np.array([5., 1.])  # (2,)
c = np.linalg.solve(P, x)  # (2,)
print(c.tolist(), (P@c).tolist())''',
'change_basis': '''P = np.array([[1., 1.], [1., -1.]])  # (2,2)
A = np.array([[2., 1.], [1., 2.]])  # (2,2)
C = np.linalg.solve(P, A@P)  # (2,2)
x = np.array([4., 2.])  # (2,)
print(C.tolist(), np.linalg.solve(P, x).tolist())
print((A@A@x).tolist())''',
'orthogonal_qr': '''A = np.array([[1., 1.], [1., 0.], [0., 1.]])  # (3,2)
q1 = A[:, 0]/np.linalg.norm(A[:, 0])  # (3,)
u2 = A[:, 1] - q1*(q1@A[:, 1])  # (3,)
Q = np.column_stack([q1, u2/np.linalg.norm(u2)])  # (3,2)
R = Q.T@A  # (2,2)
print(np.round(Q, 6).tolist(), np.round(R, 6).tolist())
print(np.allclose(Q.T@Q, np.eye(2)), np.allclose(Q@R, A))''',
'determinant': '''A = np.array([[2., 1.], [0., 3.]])  # (2,2)
S = A[[1, 0]]  # (2,2), one row swap
print(round(np.linalg.det(A), 6), round(np.linalg.det(S), 6))
print(round(np.linalg.det(2*A), 6), np.trace(A))''',
'eigen': '''A = np.array([[2., 1.], [1., 2.]])  # (2,2)
x = np.array([1., 0.])  # (2,)
for _ in range(4):
    x = A@x; x /= np.linalg.norm(x)  # (2,)
print(np.round(x, 6).tolist(), round(x@A@x, 6))
print((A@np.array([1, 1])).tolist(), (A@np.array([1, -1])).tolist())''',
'symmetric': '''S = np.array([[2., 1.], [1., 2.]])  # (2,2)
Q = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)  # (2,2)
D = np.diag([3., 1.])  # (2,2)
x = np.array([2., -1.])  # (2,)
print(np.allclose(Q@D@Q.T, S), x@S@x)
print(np.linalg.eigvalsh(S).tolist())''',
'svd': '''A = np.array([[1., 1.], [1., 1.], [0., 0.]])  # (3,2)
u = np.array([1., 1., 0.])/np.sqrt(2)  # (3,)
v = np.array([1., 1.])/np.sqrt(2)  # (2,)
print(np.allclose(2*np.outer(u, v), A))
print(np.linalg.svd(A, compute_uv=False).round(6).tolist())
print((np.linalg.pinv(A)@np.array([2., 4., 5.])).round(6).tolist())''',
'low_rank': '''A = np.diag([5., 2., 1.])  # (3,3)
Ar = np.diag([5., 0., 0.])  # (3,3), rank one
print(round(np.linalg.norm(A-Ar, 'fro')**2, 6), np.linalg.norm(A-Ar, 2))
read = np.array([[1., 2., 0.]])  # (1,3)
write = np.array([[1.], [2.], [-1.]])  # (3,1)
x = np.array([1., 1., 1.])  # (3,)
print((write@(read@x)).tolist(), read.size+write.size, A.size)''',
'pca': '''X = np.array([[3., 3.], [-1., -1.], [2., 0.], [0., 2.]])  # (4,2)
mean = X.mean(axis=0); C = X-mean  # (2,), (4,2)
v = np.array([1., 1.])/np.sqrt(2)  # (2,)
Z = C@v; reconstructed = np.outer(Z, v)+mean  # (4,), (4,2)
print(mean.tolist(), np.round(C.T@C/3, 6).tolist())
print(np.round(Z, 6).tolist(), round(np.sum((X-reconstructed)**2), 6))
print(round(np.sum(Z**2)/np.sum(C**2), 6))''',
'outer': '''u = np.array([1, 2])  # (2,)
v = np.array([3, -1, 2])  # (3,)
x = np.array([2, 1, 0])  # (3,)
A = np.outer(u, v)  # (2,3)
print(A.tolist(), (A@x).tolist(), (u*(v@x)).tolist())''',
'batches': '''X = np.arange(12).reshape(2, 2, 3)  # (B=2,T=2,d=3)
W = np.array([[1, 0], [0, 1], [1, 1]])  # (3,2)
b = np.array([10, -1])  # (2,)
Y = X@W+b  # (2,2,2)
print(Y.tolist())
print(np.kron(np.eye(2, dtype=int), W.T).tolist())''',
'contractions': '''Q = np.array([[1., 0.], [0., 1.]])  # (T=2,dk=2)
K = Q.copy(); V = np.array([[2., 0.], [0., 4.]])  # (2,2), (S=2,dv=2)
L = np.einsum('id,jd->ij', Q, K)/np.sqrt(2)  # (T,S)=(2,2), scores
A = np.exp(L-L.max(axis=-1, keepdims=True))  # (2,2)
A /= A.sum(axis=-1, keepdims=True)
O = np.einsum('ij,jv->iv', A, V)  # (2,2)
print(np.round(L, 6).tolist(), np.round(A, 6).tolist())
print(np.round(O, 6).tolist())''',
'calculus': '''W = np.array([[1., 2.], [0., -1.]])  # (2,2)
x = np.array([3., 4.]); g = np.array([2., -1.])  # (2,), (2,)
dW = np.outer(g, x); dx = W.T@g  # (2,2), (2,)
E = np.array([[0., 1.], [0., 0.]])  # (2,2)
h = 1e-5
fd = (g@((W+h*E)@x)-g@((W-h*E)@x))/(2*h)
print(dW.tolist(), dx.tolist(), round(fd, 6))''',
'conditioning': '''A = np.diag([1., 1e-5])  # (2,2)
b = np.array([1., 0.]); db = np.array([0., 1e-5])  # (2,), (2,)
x = np.linalg.solve(A, b); changed = np.linalg.solve(A, b+db)  # (2,)
s = np.linalg.svd(A, compute_uv=False)  # (2,)
print(round(np.linalg.cond(A)), np.round(changed-x, 6).tolist())
print(int(np.sum(s > 1e-4*s[0])), round(np.linalg.cond(A.T@A)))''',
'precision': '''for dtype in (np.float32, np.float64):
    a = dtype(2**24); b = dtype(1)
    recovered = (a+b)-a
    print(dtype.__name__, float(recovered), float(np.finfo(dtype).eps))
x = np.array([3., 4.], dtype=np.float64)  # (2,)
print(float(x@x), np.isfinite(x).all())''',
}


def run_item(name: str):
    """Execute the exact textbook snippet and return both values and transcript."""
    env = {'np': np}
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        exec(compile(SNIPPETS[name], f'<math2:{name}>', 'exec'), env)
    return env, stream.getvalue()


def benchmark():
    """Four CPU sizes; allocation excluded, warmed, seven groups, fixed seed."""
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(4)
    torch.manual_seed(0)
    out = ROOT/'runs/math/math2'
    out.mkdir(parents=True, exist_ok=True)
    sizes = [128, 256, 512, 1024]
    rows = []
    for n in sizes:
        a = torch.randn(n, n, dtype=torch.float64)  # (n,n)
        b = torch.randn(n, n, dtype=torch.float64)  # (n,n)
        c = torch.empty_like(a)  # (n,n)
        for _ in range(5):
            torch.mm(a, b, out=c)
        repeats = max(2, 4096//n)
        samples = []
        for _ in range(7):
            start = time.perf_counter()
            for _ in range(repeats):
                torch.mm(a, b, out=c)
            samples.append((time.perf_counter()-start)/repeats)
        rows.append({'n': n, 'seconds': float(np.median(samples)),
                     'samples_seconds': samples, 'repeats': repeats,
                     'flops': 2*n**3})
    ns = np.array(sizes, dtype=float)
    ts = np.array([r['seconds'] for r in rows])
    cubic = float((ns**3)@ts / ((ns**3)@(ns**3)))
    slope, intercept = np.polyfit(np.log(ns), np.log(ts), 1)
    for r in rows:
        r['cubic_seconds'] = cubic*r['n']**3
        r['gflops_per_second'] = r['flops']/r['seconds']/1e9
    record = {'machine': platform.machine(), 'python': platform.python_version(),
              'numpy': np.__version__, 'torch': torch.__version__, 'threads': 4,
              'dtype': 'float64', 'seed': 0, 'warmups': 5, 'groups': 7,
              'rows': rows, 'cubic_seconds_per_n3': cubic,
              'loglog_slope': float(slope), 'loglog_intercept': float(intercept)}
    (out/'benchmark.json').write_text(json.dumps(record, indent=2)+'\n')
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.loglog(ns, ts*1e3, 'o-', label='observed median')
    ax.loglog(ns, cubic*ns**3*1e3, '--', label='least-squares c n³')
    ax.set(xlabel='square matrix width n', ylabel='milliseconds per matmul',
           title='CPU float64 matmul, four threads (local observation)')
    ax.legend(); ax.grid(alpha=.25)
    path = ROOT/'tutorial/figures/math/math2_matmul_timing.png'
    fig.savefig(path, dpi=160); plt.close(fig)
    print(json.dumps(record, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--item', choices=list(SNIPPETS))
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    else:
        for name in ([args.item] if args.item else SNIPPETS):
            print(f'[{name}]')
            print(run_item(name)[1], end='')

if __name__ == '__main__':
    main()
