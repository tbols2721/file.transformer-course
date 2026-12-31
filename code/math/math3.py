"""CPU checks for Math Foundations 3. Run --item all, --experiment, --figures.

SNIPPETS are the literal textbook examples; capture_item runs each in a fresh
namespace. Tape is adapted from prereq NN05's scalar tape, with local validation.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/math/math3'
FIG = ROOT / 'tutorial/figures/math'


class Tape:
    def __init__(self):
        self.nodes = []
    def node(self, value, parents=()):
        if not np.isfinite(value):
            raise ValueError('nonfinite value')
        for parent, partial in parents:
            if not 0 <= parent < len(self.nodes) or not np.isfinite(partial):
                raise ValueError('invalid edge')
        self.nodes.append((float(value), tuple(parents)))
        return len(self.nodes) - 1
    def add(self, a, b):
        return self.node(self.nodes[a][0] + self.nodes[b][0], ((a, 1), (b, 1)))
    def mul(self, a, b):
        x, y = self.nodes[a][0], self.nodes[b][0]
        return self.node(x*y, ((a, y), (b, x)))
    def tanh(self, a):
        y = np.tanh(self.nodes[a][0])
        return self.node(y, ((a, 1-y*y),))
    def backward(self, out, seed=1.):
        if not 0 <= out < len(self.nodes) or not np.isfinite(seed):
            raise ValueError('invalid output or seed')
        adj = [0.] * len(self.nodes)
        adj[out] = seed
        for child in range(out, -1, -1):
            if adj[child] == 0:
                continue
            for parent, partial in self.nodes[child][1]:
                adj[parent] += adj[child] * partial
        return adj


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def central_jacobian(f, x, h=1e-5):
    """Fresh copies preserve state; smooth moderate-scale fixtures only."""
    x = np.asarray(x, dtype=np.float64)
    columns = []
    for j in range(x.size):
        plus, minus = x.copy(), x.copy()
        plus.flat[j] += h
        minus.flat[j] -= h
        if plus.flat[j] == x.flat[j] or minus.flat[j] == x.flat[j]:
            raise ValueError('collapsed stencil')
        columns.append((np.asarray(f(plus))-np.asarray(f(minus))) / (2*h))
    return np.stack(columns, axis=-1)


def network(x=None, w=None, b=None, v=None, c=None, target=None):
    """One column-vector example, 2 inputs -> 2 ReLUs -> 2 outputs."""
    x = np.array([1., 2.]) if x is None else x  # (2,)
    w = np.array([[1., 1.], [-1., 1.]]) if w is None else w  # (2,2)
    b = np.zeros(2) if b is None else b  # (2,)
    v = np.array([[1., 2.], [0., -1.]]) if v is None else v  # (2,2)
    c = np.zeros(2) if c is None else c  # (2,)
    target = np.array([1., 1.]) if target is None else target  # (2,)
    a = w @ x + b  # (2,)
    hidden = np.maximum(a, 0)  # (2,)
    output = v @ hidden + c  # (2,)
    error = output - target  # (2,)
    da = (v.T @ error) * (a > 0)  # (2,)
    values = dict(a=a, hidden=hidden, output=output, loss=.5*(error@error))
    gradients = dict(x=w.T@da, w=np.outer(da, x), b=da,
                     v=np.outer(error, hidden), c=error)
    return values, gradients


def schedule(t, warmup=4., total=12., peak=1.):
    """Real extension for plotting; training samples positive integer t."""
    t = np.asarray(t, dtype=float)
    if np.any(t < 0) or not 0 < warmup < total:
        raise ValueError('invalid schedule domain')
    ramp = peak * np.minimum(t/warmup, 1)
    progress = np.clip((t-warmup)/(total-warmup), 0, 1)
    cosine = np.where(t <= warmup, ramp, peak*(1+np.cos(np.pi*progress))/2)
    inverse = peak*np.sqrt(warmup/np.maximum(t, warmup))
    inverse = np.where(t <= warmup, ramp, inverse)
    return ramp, cosine, inverse


SNIPPETS = {
'limits': '''import numpy as np
x = np.array([.9, .99, 1.01, 1.1])  # (4,)
y = (x*x - 1)/(x - 1)  # (4,)
print(np.round(y, 6))''',
'derivative': '''import numpy as np
h = np.array([.5, .25, -.25])  # (3,)
quotient = ((3+h)**2 - 9)/h  # (3,)
print(quotient)
print(h*h)''',
'finite_difference': '''import numpy as np
h = np.array([.5, .25, .125])  # (3,)
d = ((2+h)**3 - (2-h)**3)/(2*h)  # (3,)
print(d)
print(d - 12)''',
'sum': '''import numpy as np
x = 2.
value = 4*x*x - 3*x + 7
slope = 8*x - 3
print(value, slope)''',
'product': '''import numpy as np
x = 2.
f, g = x*x + 1, 3*x - 2
parts = np.array([2*x*g, f*3])  # (2,)
print(f*g, parts, parts.sum())''',
'quotient': '''import numpy as np
x = 2.
u, v = x*x+1, x-1
print(u/v, (2*x*v-u)/v**2)''',
'chain': '''import numpy as np
x = 2.
u = 3*x + 1
print(u, u*u, 2*u*3)''',
'powers': '''import numpy as np
x, n = 2., 3
print(x**n, n*x**(n-1))
print(x**(-3), -3*x**(-4))''',
'exponential': '''import numpy as np
x = 0.
print(np.exp(2*x), 2*np.exp(2*x))
print(f"{np.exp(1):.6f}")''',
'logarithm': '''import numpy as np
x = 2.
print(f"{np.log(x):.6f} {1/x:.6f}")
print(f"{-np.log(.25):.6f} {-1/.25:.6f}")''',
'roots': '''import numpy as np
x = 4.
print(1/x, -1/x**2)
print(np.sqrt(x), 1/(2*np.sqrt(x)))''',
 'trig': '''import numpy as np
x = 0.
print(np.sin(x), np.cos(x), -np.sin(x))
print(f"{(np.pi/180)*np.cos(x):.6f}")''',
'sigmoid': '''import numpy as np
x = np.log(3.)
p = 1/(1+np.exp(-x))
print(f"{p:.6f} {p*(1-p):.6f}")''',
 'tanh': '''import numpy as np
x = np.log(3.)/2
h = np.tanh(x)
print(f"{h:.6f} {1-h*h:.6f}")''',
'relu': '''import numpy as np
x = np.array([-2., 0., 3.])  # (3,)
print(np.maximum(x, 0))
print((x > 0).astype(float))
h = .125
print((max(0,h)-max(0,-h))/(2*h))''',
'partials': '''import numpy as np
x, y = 2., 1.
print(x*x*y + 3*y)
print(np.array([2*x*y, x*x+3]))  # (2,)''',
'gradient': '''import numpy as np
g = np.array([3., 4.])  # (2,)
u = g/np.linalg.norm(g)  # (2,)
print(u)
print(g@u, g@(-u))''',
'jacobian': '''import numpy as np
x, y = 2., 3.
J = np.array([[2*x, 1], [y, x], [1, -2]])  # (3,2)
h = np.array([.1, -.2])  # (2,)
print(J)
print(J@h)
print(np.array([h[0]**2, h[0]*h[1], 0]))  # (3,)''',
'vector_chain': '''import numpy as np
A = np.array([[1., 1.], [2., 1.]])  # (2,2)
B = np.array([[6., 3.]])  # (1,2)
v = np.array([1., -1.])  # (2,)
print(B@A)
print(B@(A@v))
print(A.T@B.T)''',
'softmax': '''import numpy as np
z = np.log(np.array([1., 3.]))  # (2,)
p = softmax(z)  # (2,)
J = np.diag(p)-np.outer(p,p)  # (2,2)
print(p)
print(J)
print(np.allclose(J, central_jacobian(softmax,z), atol=1e-9, rtol=1e-7))
print(p - np.array([1., 0.]))  # (2,)''',
'hessian': '''import numpy as np
H = np.diag([2., 8.])  # (2,2)
eigenvalues = np.linalg.eigvalsh(H)  # (2,)
print(eigenvalues, eigenvalues[-1]/eigenvalues[0])
print(np.array([1.,1.]) @ H @ np.array([1.,1.]))''',
'taylor': '''import numpy as np
h = .25
linear = 9 + 6*h
quadratic = linear + h*h
print(linear, quadratic, (3+h)**2)
print(linear - 9, quadratic - linear)''',
'descent': '''import numpy as np
for lr in (.25, .75, 1., 1.25):
    x = 1.
    history = [x]
    for _ in range(3):
        x -= lr*2*x
        history.append(x)
    print(lr, history)''',
'convexity': '''import numpy as np
x, y, t = -1., 3., .25
chord = (1-t)*x*x + t*y*y
middle = ((1-t)*x+t*y)**2
print(chord, middle, chord-middle)
print(np.array([.1**4, -.1**4]).round(6))  # (2,)''',
'integrals': '''import numpy as np
n = 4
left = np.arange(n)/n  # (4,)
right = np.arange(1,n+1)/n  # (4,)
print(np.mean(left**2), np.mean(right**2))
print(f"integral={1/3:.6f} Z={.5:.6f} E={2/3:.6f}")''',
'backprop': '''import numpy as np
values, gradients = network()
for name, value in values.items():
    print(name, value)
for name, value in gradients.items():
    print("d"+name, value)''',
'autodiff': '''import numpy as np
tape = Tape()
x, y = tape.node(2), tape.node(3)
out = tape.mul(tape.add(x,y),x)
adj = tape.backward(out)
print(tape.nodes[out][0], adj[x], adj[y])
print(tape.backward(out, 2)[:2])''',
'numerics': '''import numpy as np
for h in (1e-2, 1e-5, 1e-8, 1e-16):
    d = (np.exp(1+h)-np.exp(1-h))/(2*h)
    print(f"{h:.0e} {abs(d-np.exp(1)):.3e}")
h = .125
print(((1e16+(2+h)**2)-(1e16+(2-h)**2))/(2*h))
print(((2+h)**2-(2-h)**2)/(2*h))
print(2+1e-20 == 2)''',
'constraints': '''import numpy as np
x, y, multiplier = .5, .5, 1.
print(x+y, x*x+y*y, 2*x-multiplier, 2*y-multiplier)
p = softmax(np.log(np.array([1.,3.])))  # (2,)
print(p, p.sum())''',
'sgd': '''import numpy as np
from itertools import product
g = np.array([-2., 0., 2., 4.])  # (4,)
pairs = np.array(list(product(g, repeat=2)))  # (16,2)
means = pairs.mean(axis=1)  # (16,)
print(g.mean(), g.var())
print(means.mean(), means.var())''',
'momentum': '''import numpy as np
x, velocity = 1., 0.
for t in range(1,4):
    gradient = x
    velocity = .5*velocity + gradient
    x -= .25*velocity
    print(t, gradient, velocity, x)''',
'adam': '''import numpy as np
x, m, v = 1., 0., 0.
for t, g in enumerate((2., -1., 2.), 1):
    m, v = .5*m+.5*g, .5*v+.5*g*g
    mh, vh = m/(1-.5**t), v/(1-.5**t)
    x -= .1*mh/(np.sqrt(vh)+1e-8)
    print(f"{t} {m:.6f} {v:.6f} {mh:.6f} {vh:.6f} {x:.6f}")''',
'schedules': '''import numpy as np
t = np.array([0., 2., 4., 8., 12.])  # (5,)
ramp, cosine, inverse = schedule(t)  # each (5,)
print(ramp)
print(cosine.round(6))
print(inverse.round(6))'''
}


def capture_item(name):
    stream = io.StringIO()
    scope = dict(softmax=softmax, central_jacobian=central_jacobian,
                 network=network, Tape=Tape, schedule=schedule)
    with np.printoptions(precision=6, suppress=True), contextlib.redirect_stdout(stream):
        exec(compile(SNIPPETS[name], f'<math3:{name}>', 'exec'), scope)
    return stream.getvalue()


def experiment():
    records = []
    for lr in (.05, .15, .2, .25):
        x = np.array([1., 1.])  # (2,)
        history = [x.copy()]
        for _ in range(20):
            x -= lr*np.array([1., 10.])*x
            history.append(x.copy())
        history = np.array(history)  # (21,2)
        loss = .5*(history[:,0]**2+10*history[:,1]**2)  # (21,)
        records.append(dict(lr=lr, factor_y=1-10*lr,
                            final_loss=float(loss[-1]), final_x=x.tolist(),
                            history=history.tolist(), loss=loss.tolist()))
    return records


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 12, 241)
    fig, ax = plt.subplots(figsize=(7,4))
    for y, label in zip(schedule(t), ('warmup then constant', 'warmup + cosine', 'warmup + inverse sqrt')):
        ax.plot(t, y, label=label)
    ax.set(xlabel='Update index (continuous extension)', ylabel='Learning rate / peak',
           title='Same warmup, different decay functions')
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(FIG/'math3_schedules.png', dpi=150); plt.close(fig)
    grid = np.linspace(-1.2,1.2,241)
    X, Y = np.meshgrid(grid,grid)
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].contour(X,Y,.5*(X*X+10*Y*Y),levels=[.05,.2,.5,1,2,5],colors='gray')
    for row in experiment():
        hist = np.array(row['history'])
        axes[0].plot(hist[:9,0],hist[:9,1],'.-',label=f"eta={row['lr']}")
        axes[1].semilogy(range(21),row['loss'],label=f"eta={row['lr']}")
    axes[0].set(xlim=(-.1,1.1),ylim=(-1.2,1.2),xlabel='x (curvature 1)',ylabel='y (curvature 10)',title='First eight steps; divergent path leaves frame')
    axes[1].set(xlabel='Updates',ylabel='Loss (log scale)',title='All twenty steps')
    axes[1].legend(); fig.tight_layout(); fig.savefig(FIG/'math3_descent.png',dpi=150); plt.close(fig)
    x = np.linspace(2.4,3.6,200)
    fig,ax=plt.subplots(figsize=(6,4))
    ax.plot(x,x*x,label='square / exact quadratic model')
    ax.plot(x,9+6*(x-3),'--',label='first-order model at 3')
    ax.scatter([3,3.25],[9,3.25**2])
    ax.set(xlabel='x',ylabel='f(x)',title='A tangent prediction leaves a quadratic error')
    ax.legend(); fig.tight_layout(); fig.savefig(FIG/'math3_taylor.png',dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--item', choices=['all']+list(SNIPPETS), default='all')
    parser.add_argument('--experiment', action='store_true')
    parser.add_argument('--figures', action='store_true')
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    if args.figures:
        figures()
    if args.experiment:
        rows = experiment()
        print('lr factor_y loss_after_20 x_after_20 y_after_20')
        for r in rows:
            print(f"{r['lr']:.2f} {r['factor_y']:.2f} {r['final_loss']:.9f} {r['final_x'][0]:.9f} {r['final_x'][1]:.9f}")
        if args.save:
            RUN.mkdir(parents=True, exist_ok=True)
            (RUN/'experiment.json').write_text(json.dumps(rows,indent=2)+'\n')
    elif not args.figures:
        names = list(SNIPPETS) if args.item == 'all' else [args.item]
        output = {name:capture_item(name) for name in names}
        for name, result in output.items():
            print(f'[{name}]\n{result}',end='')
        if args.save:
            RUN.mkdir(parents=True,exist_ok=True)
            (RUN/'outputs.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__ == '__main__':
    main()
