"""
00_neural_net_numpy.py -- A complete neural network, trained with
hand-written backpropagation, in plain NumPy. No magic.

Task: XOR. Output 1 if exactly one of the two inputs is 1.
    (0,0)->0  (0,1)->1  (1,0)->1  (1,1)->0
A single neuron cannot solve XOR (it isn't linearly separable); one hidden
layer can. Read alongside tutorial/03_neural_networks_from_zero.md.

Run:
    OMP_NUM_THREADS=4 .venv/bin/python code/00_neural_net_numpy.py   # from the repository root
"""

import numpy as np

rng = np.random.default_rng(0)

# ---- Data: 4 examples, 2 features each --------------------------------------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)   # (4, 2)
y = np.array([0, 1, 1, 0])                                       # (4,) class ids

# ---- Parameters: 2 -> 8 hidden -> 2 classes -----------------------------------
H = 8
W1 = rng.normal(0, 1, (2, H))     # (in, out) because we compute x @ W
b1 = np.zeros(H)
W2 = rng.normal(0, 1, (H, 2))
b2 = np.zeros(2)
lr = 0.5


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


for step in range(2001):
    # ---------------- forward pass: input -> prediction -> loss ---------------
    z1 = X @ W1 + b1              # (4, H)  linear layer
    h = np.maximum(0, z1)         # (4, H)  ReLU non-linearity
    logits = h @ W2 + b2          # (4, 2)  linear layer -> raw scores
    p = softmax(logits)           # (4, 2)  probabilities
    loss = -np.log(p[np.arange(4), y]).mean()   # cross-entropy

    # ---------------- backward pass: chain rule, from the loss backwards ------
    # d loss / d logits for softmax + cross-entropy is famously simple:
    # (predicted probabilities) - (one-hot of the true class), averaged.
    dlogits = p.copy()
    dlogits[np.arange(4), y] -= 1
    dlogits /= 4                  # because loss was a mean over 4 examples
    dW2 = h.T @ dlogits           # (H, 2)  since logits = h @ W2
    db2 = dlogits.sum(axis=0)     # (2,)
    dh = dlogits @ W2.T           # (4, H)  gradient flowing into h
    dz1 = dh * (z1 > 0)           # ReLU passes gradient only where z1 > 0
    dW1 = X.T @ dz1               # (2, H)
    db1 = dz1.sum(axis=0)

    # ---------------- update: one step of gradient descent --------------------
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if step % 400 == 0:
        print(f"step {step:4d}  loss {loss:.4f}  predictions {p.argmax(1)}")

print("\nfinal probabilities of class 1:", np.round(p[:, 1], 3), " targets:", y)

# ---- Gradient check: compare one analytic gradient with a numerical one -----
# Nudge a single weight by +-eps and measure how the loss changes. If our
# backprop is right, the two numbers agree to many decimal places.
def loss_fn(W1_):
    h_ = np.maximum(0, X @ W1_ + b1)
    p_ = softmax(h_ @ W2 + b2)
    return -np.log(p_[np.arange(4), y]).mean()

z1 = X @ W1 + b1
h = np.maximum(0, z1)
p = softmax(h @ W2 + b2)
dlogits = p.copy(); dlogits[np.arange(4), y] -= 1; dlogits /= 4
dW1 = X.T @ ((dlogits @ W2.T) * (z1 > 0))
eps = 1e-5
Wp, Wm = W1.copy(), W1.copy()
Wp[0, 0] += eps; Wm[0, 0] -= eps
numeric = (loss_fn(Wp) - loss_fn(Wm)) / (2 * eps)
print(f"gradient check dL/dW1[0,0]: backprop {dW1[0, 0]:.8f}  numerical {numeric:.8f}")
