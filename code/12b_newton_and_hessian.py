"""Chapter 18.12: deterministic CPU evidence, with no files written.

Run: OMP_NUM_THREADS=4 .venv/bin/python code/12b_newton_and_hessian.py
The report rounds ordinary values and prints bounds for numerical residuals.
"""

import math

import numpy as np
import torch

from transformer import Transformer, TransformerConfig


def newton_step(hessian, gradient, damping=0.0):
    """Solve for the step; do not construct an inverse."""
    return np.linalg.solve(hessian + damping * np.eye(len(gradient)), -gradient)


def quadratic_loss(hessian, point):
    return float(0.5 * point @ hessian @ point)


def gd_to_relative_distance(hessian, start, rate, target=0.01):
    """First update count at which ||theta|| / ||start|| <= target."""
    point = start.copy()
    initial_norm = np.linalg.norm(start)
    for steps in range(1, 100_001):
        previous_ratio = np.linalg.norm(point) / initial_norm
        point -= rate * (hessian @ point)
        ratio = np.linalg.norm(point) / initial_norm
        if ratio <= target:
            return steps, previous_ratio, ratio
    raise RuntimeError("GD did not reach the distance target")


def quadratic_demo():
    hessian = np.diag([1.0, 100.0])
    start = np.array([-9.0, 1.0])
    gradient = hessian @ start
    step = newton_step(hessian, gradient)
    steps, before, after = gd_to_relative_distance(hessian, start, 0.019)
    sweep = []
    for condition in (1, 10, 100, 1000):
        matrix = np.diag([1.0, float(condition)])
        rate = 2.0 / (1.0 + condition)
        count, _, _ = gd_to_relative_distance(matrix, start, rate)
        contraction = (condition - 1.0) / (condition + 1.0)
        predicted = 1 if condition == 1 else math.ceil(math.log(0.01) / math.log(contraction))
        sweep.append((condition, rate, contraction, count, predicted))
    return dict(hessian=hessian, start=start, gradient=gradient, step=step,
                final=start + step, steps=steps, before=before, after=after, sweep=sweep)


def preconditioner_demo():
    # Rotate the same eigenvalues through pi/4; write exact entries for stable output.
    hessian = np.array([[50.5, -49.5], [-49.5, 50.5]])
    point = np.ones(2)
    gradient = hessian @ point
    beta2, epsilon = 0.98, 1e-9
    moment = (1.0 - beta2) * gradient**2
    corrected = moment / (1.0 - beta2)
    scale = 1.0 / (np.sqrt(corrected) + epsilon)
    # For a fixed positive preconditioner P, inspect P^(1/2) H P^(1/2).
    scaled = np.sqrt(scale)[:, None] * hessian * np.sqrt(scale)[None, :]
    jacobi = np.diag(1.0 / np.sqrt(np.diag(hessian)))
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    inverse_sqrt = (eigenvectors * eigenvalues**-0.5) @ eigenvectors.T
    whitened = inverse_sqrt @ hessian @ inverse_sqrt
    return dict(hessian=hessian, gradient=gradient, corrected=corrected,
                scale=scale, eigenvalues=eigenvalues,
                condition=np.linalg.cond(hessian),
                scaled_condition=np.linalg.cond(scaled),
                jacobi_condition=np.linalg.cond(jacobi @ hessian @ jacobi),
                whitened=whitened, whitened_condition=np.linalg.cond(whitened))


def saddle_demo():
    hessian = np.diag([2.0, -2.0])  # f(x,y) = x^2 - y^2
    start = np.array([1.0, 2.0])
    gradient = hessian @ start
    step = newton_step(hessian, gradient)
    damped_step = newton_step(hessian, gradient, damping=3.0)
    return dict(hessian=hessian, start=start, gradient=gradient, step=step,
                final=start + step, gd=start - 0.1 * gradient,
                damped_step=damped_step, damped=start + damped_step)


def quartic_loss(x):
    return x**4 / 4.0 - x**2 / 2.0


def overshoot_demo():
    start = 0.6
    gradient = start**3 - start
    hessian = 3.0 * start**2 - 1.0
    full = -gradient / hessian
    damping = 1.2
    damped = -gradient / (hessian + damping)
    return dict(start=start, gradient=gradient, hessian=hessian, step=full,
                final=start + full, damping=damping, damped_step=damped,
                damped=start + damped)


def storage_demo():
    # The exact block-F model: 12_optimization_experiments.py:536-541.
    # Its vocabulary is OFFSET + 10 in 02_train_reverse_task.py:27-28.
    # fork_rng keeps importing/calling this module from changing a caller's seed.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config = TransformerConfig(src_vocab=13, tgt_vocab=13, d_model=64,
                                   n_layers=2, n_heads=4, d_ff=256,
                                   dropout=0.1, max_len=64)
        model = Transformer(config).cpu()
    decayed = sum(p.numel() for name, p in model.named_parameters()
                  if p.dim() >= 2 and "lut" not in name and "norm" not in name)
    parameters = sum(p.numel() for p in model.parameters())
    entries = parameters**2
    bytes_per_entry = torch.empty((), dtype=torch.float32).element_size()  # ()
    size = entries * bytes_per_entry
    return dict(parameters=parameters, decayed=decayed, other=parameters-decayed,
                entries=entries, bytes_per_entry=bytes_per_entry, bytes=size,
                gib=size / 2**30, leading_cholesky_flops=parameters**3 / 3)


def tiny_loss(theta):
    """One tanh neuron, mean squared error / 2, plus a quadratic penalty."""
    inputs = theta.new_tensor([-1.0, 0.0, 1.0, 2.0])  # (4,)
    targets = theta.new_tensor([-0.5, 0.0, 0.5, 1.0])  # (4,)
    predictions = torch.tanh(theta[0] * inputs + theta[1])  # (4,)
    residual = predictions - targets  # (4,)
    return 0.5 * residual.square().mean() + 0.05 * theta.square().sum()  # ()


def hvp(loss_fn, theta, vector):
    """Reverse-over-reverse AD: grad_theta(grad(loss) dot vector)."""
    point = theta.detach().clone().requires_grad_(True)  # (P,)
    direction = vector.detach()  # (P,), fixed when differentiating
    loss = loss_fn(point)  # ()
    gradient, = torch.autograd.grad(loss, point, create_graph=True)  # (P,)
    directional_derivative = torch.dot(gradient, direction)  # ()
    product, = torch.autograd.grad(directional_derivative, point)  # (P,)
    return product.detach()  # (P,)


def gradient_at(loss_fn, theta):
    point = theta.detach().clone().requires_grad_(True)  # (P,)
    gradient, = torch.autograd.grad(loss_fn(point), point)  # (P,)
    return gradient.detach()  # (P,)


def finite_difference_hvp(loss_fn, theta, vector, delta):
    above = gradient_at(loss_fn, theta + delta * vector)  # (P,)
    below = gradient_at(loss_fn, theta - delta * vector)  # (P,)
    return (above - below) / (2.0 * delta)  # (P,)


def power_iteration(matvec, initial, iterations):
    vector = initial / torch.linalg.vector_norm(initial)  # (P,)
    for _ in range(iterations):
        product = matvec(vector)  # (P,)
        vector = product / torch.linalg.vector_norm(product)  # (P,)
    return float(torch.dot(vector, matvec(vector))), vector  # scalar, (P,)


def hvp_demo():
    theta = torch.tensor([0.2, -0.3], dtype=torch.float64)  # (2,)
    vector = torch.tensor([0.6, -0.8], dtype=torch.float64)  # (2,), unit length
    delta, tolerance = 1e-5, 1e-7
    product = hvp(tiny_loss, theta, vector)  # (2,)
    finite_difference = finite_difference_hvp(tiny_loss, theta, vector, delta)  # (2,)
    max_error = float((product - finite_difference).abs().max())
    iterations = 40
    estimate, direction = power_iteration(lambda v: hvp(tiny_loss, theta, v),
                                         torch.ones_like(theta), iterations)  # scalar, (2,)
    # This dense Hessian is ONLY a tiny-model oracle, never a Transformer allocation.
    dense = torch.autograd.functional.hessian(tiny_loss, theta)  # (2, 2)
    eigenvalues = torch.linalg.eigvalsh(dense)  # (2,)
    eigen_error = abs(estimate - float(eigenvalues[-1]))
    residual = float(torch.linalg.vector_norm(hvp(tiny_loss, theta, direction)
                                             - estimate * direction))
    return dict(theta=theta, vector=vector, delta=delta, tolerance=tolerance,
                product=product, finite_difference=finite_difference, max_error=max_error,
                iterations=iterations, estimate=estimate, eigenvalues=eigenvalues,
                eigen_error=eigen_error, residual=residual)


def pair(values, digits=3):
    return "(" + ", ".join(f"{float(value):.{digits}f}" for value in values) + ")"


def main():
    q = quadratic_demo()
    print("[A: quadratic and gradient descent]")
    print(f"H diagonal = {pair(np.diag(q['hessian']), 0)}; start = {pair(q['start'], 0)}")
    print(f"loss = {quadratic_loss(q['hessian'], q['start']):.1f}; gradient = {pair(q['gradient'], 0)}")
    print(f"Newton step = {pair(q['step'], 0)}; new point = {pair(q['final'], 0)}")
    print(f"Newton distance <= 1e-12: {np.linalg.norm(q['final']) <= 1e-12}")
    print(f"GD eta = 0.019; coordinate factors = {pair(1 - 0.019 * np.diag(q['hessian']))}")
    print(f"GD first relative distance <= 0.01: step {q['steps']}")
    print("kappa | eta = 2/(L+mu) | contraction | steps to relative distance <= 0.01")
    for condition, rate, contraction, steps, _ in q['sweep']:
        print(f"{condition:4d} | {rate:.6f} | {contraction:.6f} | {steps}")

    d = preconditioner_demo()
    print("\n[B: rotated curvature and diagonal scaling]")
    print(f"H rows = {pair(d['hessian'][0], 1)}, {pair(d['hessian'][1], 1)}")
    print(f"eigenvalues = {pair(d['eigenvalues'], 0)}; condition = {d['condition']:.0f}")
    print(f"at (1, 1): gradient = {pair(d['gradient'], 0)}")
    print(f"first Adam v_hat = {pair(d['corrected'], 0)}; beta2 = 0.98; epsilon = 1e-9")
    print(f"condition after Adam diagonal scaling = {d['scaled_condition']:.0f}")
    print(f"condition after inverse Hessian-diagonal scaling = {d['jacobi_condition']:.0f}")
    print(f"condition after full Newton coordinate change = {d['whitened_condition']:.0f}")

    s = saddle_demo()
    print("\n[C: saddle and damping]")
    print(f"f = x^2 - y^2; start = {pair(s['start'], 0)}; gradient = {pair(s['gradient'], 0)}")
    print(f"H diagonal = {pair(np.diag(s['hessian']), 0)}; Newton step = {pair(s['step'], 0)}")
    print(f"Newton point = {pair(s['final'], 0)}; loss {quadratic_loss(s['hessian'], s['start']):.2f} -> {quadratic_loss(s['hessian'], s['final']):.2f}")
    print(f"GD eta = 0.1: point = {pair(s['gd'], 1)}; loss = {quadratic_loss(s['hessian'], s['gd']):.2f}")
    print(f"damping = 3: shifted curvatures = {pair(np.diag(s['hessian']) + 3, 0)}; step = {pair(s['damped_step'], 1)}")
    print(f"damping = 3: point = {pair(s['damped'], 1)}; loss = {quadratic_loss(s['hessian'], s['damped']):.2f}")
    o = overshoot_demo()
    print("\n[D: full-step overshoot]")
    print(f"f = x^4/4 - x^2/2; x = {o['start']:.1f}; g = {o['gradient']:.3f}; H = {o['hessian']:.2f}")
    print(f"full step = {o['step']:.1f}; new x = {o['final']:.1f}; loss {quartic_loss(o['start']):.6f} -> {quartic_loss(o['final']):.6f}")
    print(f"damping = {o['damping']:.1f}; step = {o['damped_step']:.1f}; new x = {o['damped']:.1f}; loss = {quartic_loss(o['damped']):.6f}")

    m = storage_demo()
    print("\n[E: chapter 18.7 reversal model storage]")
    print(f"parameters = {m['decayed']:,} + {m['other']:,} = {m['parameters']:,}")
    print(f"dense Hessian entries = {m['entries']:,}")
    print(f"float32 bytes/entry = {m['bytes_per_entry']}; total bytes = {m['bytes']:,}; GiB = {m['gib']:.2f}")
    print(f"dense SPD Cholesky leading P^3/3 FLOPs = {m['leading_cholesky_flops']:.3e} (formula, not timed)")

    h = hvp_demo()
    print("\n[F: autograd Hessian-vector product]")
    print("tanh(a*x+b); inputs = (-1, 0, 1, 2); targets = (-0.5, 0, 0.5, 1)")
    print("loss = mean squared error / 2 + 0.05 * (a^2+b^2)")
    print(f"theta = {pair(h['theta'], 1)}; vector = {pair(h['vector'], 1)}; dtype = float64")
    print(f"H v = {pair(h['product'], 6)}")
    print(f"central gradient difference: delta = {h['delta']:.0e}; max absolute error <= {h['tolerance']:.0e}: {h['max_error'] <= h['tolerance']}")
    print(f"power iterations = {h['iterations']}; largest eigenvalue = {h['estimate']:.6f}")
    print(f"dense tiny-model Hessian positive definite: {bool(torch.all(h['eigenvalues'] > 0))}")
    print(f"power eigenvalue error <= 1e-10: {h['eigen_error'] <= 1e-10}; eigenvector residual <= 1e-10: {h['residual'] <= 1e-10}")
    print(f"local quadratic GD eta ceiling = 2/L = {2 / h['estimate']:.6f}")


if __name__ == "__main__":
    main()
