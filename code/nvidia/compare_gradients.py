import argparse
import torch

ap = argparse.ArgumentParser()
ap.add_argument('a'); ap.add_argument('b')
ap.add_argument('--atol', type=float, default=1e-6)
args = ap.parse_args()
a = torch.load(args.a, weights_only=False)
b = torch.load(args.b, weights_only=False)
assert a['grads'].keys() == b['grads'].keys()
error = max(float((a['grads'][k] - b['grads'][k]).abs().max()) for k in a['grads'])
print(f"tensors={len(a['grads'])} max_abs_grad_diff={error:.9g} loss_diff={abs(a['loss']-b['loss']):.9g}")
assert error <= args.atol
print('gradient equivalence PASS')
