"""Deterministic Chapter 3 introductory arithmetic; no training or file writes."""
import json
import numpy as np
import torch


def relu(z):
    return np.maximum(0, z)


def neuron(x, w, b):
    z = np.dot(x, w) + b
    return float(z), float(relu(z))


def layer_parameters():
    return np.array([[.5, 1., -1.], [1., -.5, 2.]]), np.array([.25, 1., -1.])


def affine(x, w, b):
    return x @ w + b


def xor_features(x):
    w = np.array([[1., -1.], [-1., 1.]])  # (2, 2), input-by-output
    return relu(affine(x, w, np.zeros(2)))


def worked_examples():
    x = np.array([[2., -1.], [-1., 2.]])  # (2, 2)
    w, b = layer_parameters()  # (2, 3), (3,)
    z = affine(x, w, b)  # (2, 3)
    h = relu(z)  # (2, 3)
    w2 = np.array([[2.], [-1.], [.5]])  # (3, 1)
    b2 = np.array([.5])  # (1,)
    combined_w = w @ w2  # (2, 1)
    combined_b = b @ w2 + b2  # (1,)
    linear = torch.nn.Linear(2, 3, dtype=torch.float64)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor(w.T))  # (3, 2)
        linear.bias.copy_(torch.tensor(b))  # (3,)
        torch_z = linear(torch.tensor(x)).numpy()  # (2, 3)
    np.testing.assert_allclose(torch_z, z, rtol=0, atol=0)
    np.testing.assert_allclose(affine(z, w2, b2), affine(x, combined_w, combined_b), rtol=0, atol=0)
    corners = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])  # (4, 2)
    practice_x = np.array([[-2., 3.]])  # (1, 2)
    practice_z = affine(practice_x, w, b)  # (1, 3)
    real_x = np.array([[.25, .75], [2., 0.]])  # (2, 2)
    return {
        'neuron_z_a': neuron([2., -1.], [.5, 1.], .25),
        'changed_input_z_a': neuron([2., -2.], [.5, 1.], .25),
        'changed_weight_z_a': neuron([2., -1.], [.5, .25], .25),
        'scalar_composition_x_s_y': [[v, 2*v+1, 3*(2*v+1)-4] for v in [-1, 0, 2]],
        'scalar_with_relu_y': [float(3*relu(2*v+1)-4) for v in [-1, 0, 2]],
        'batch_z': z.tolist(), 'batch_h': h.tolist(),
        'shapes_X_W_Z_H_stored_weight': [list(a.shape) for a in [x, w, z, h, linear.weight]],
        'parameters': w.size + b.size,
        'combined_W': combined_w.tolist(), 'combined_b': combined_b.tolist(),
        'without_relu_y': affine(z, w2, b2).ravel().tolist(),
        'network_y': affine(h, w2, b2).ravel().tolist(),
        'xor_hidden': xor_features(corners).tolist(),
        'xor_y': xor_features(corners).sum(axis=1).tolist(),
        'practice_z': practice_z.tolist(), 'practice_h': relu(practice_z).tolist(),
        'practice_y': affine(relu(practice_z), w2, b2).ravel().tolist(),
        'practice_without_relu_y': affine(practice_z, w2, b2).ravel().tolist(),
        'real_input_xor_y': xor_features(real_x).sum(axis=1).tolist(),
        'check1_z_a': neuron([-2., 1.], [.5, -1.], .25),
        'check1_changed_weight_z_a': neuron([-2., 1.], [-1., -1.], .25),
    }


if __name__ == '__main__':
    for name, value in worked_examples().items():
        print(f'{name}: {json.dumps(value)}')
