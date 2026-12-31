"""
00_neural_net_torch.py -- The same XOR network as 00_neural_net_numpy.py, in PyTorch.
Autograd replaces the hand-written backward pass. See tutorial/04_coding_from_zero.md.

Run:
    OMP_NUM_THREADS=4 .venv/bin/python code/00_neural_net_torch.py   # from the repository root
"""

import torch
import torch.nn as nn

torch.manual_seed(0)

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([0, 1, 1, 0])


class TinyNet(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()                 # always call this first
        self.layer1 = nn.Linear(2, hidden)  # registers W1, b1 as parameters
        self.layer2 = nn.Linear(hidden, 2)  # registers W2, b2

    def forward(self, x):
        h = torch.relu(self.layer1(x))
        return self.layer2(h)              # logits


model = TinyNet()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
loss_fn = nn.CrossEntropyLoss()            # softmax + cross-entropy in one

for step in range(1001):
    logits = model(X)                      # 1. forward
    loss = loss_fn(logits, y)              # 2. loss
    optimizer.zero_grad()                  #    clear old gradients
    loss.backward()                        # 3. backward (autograd)
    optimizer.step()                       # 4. update
    if step % 250 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}  pred {logits.argmax(1).tolist()}")
