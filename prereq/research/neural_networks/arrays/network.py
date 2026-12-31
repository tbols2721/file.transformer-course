"""Manual batched float64 NumPy network, preserving scalar parameter order.

This module requires NumPy. It does not substitute Python-list computations
when NumPy is unavailable. Inputs and parameter arrays are never mutated.
"""

import math

import numpy as np


KEYS = ("W1", "b1", "W2", "b2")


def _positive_integer(number, name):
    if type(number) is not int or number < 1:
        raise ValueError(f"{name} must be a positive integer, not a boolean")


def _finite_scalar(number):
    try:
        return type(number) in (int, float) and math.isfinite(number)
    except OverflowError:
        return False


def _array(value, name, shape=None):
    if type(value) is not np.ndarray or value.dtype != np.dtype("float64"):
        raise ValueError(f"{name} must be a plain float64 ndarray")
    if value.ndim != 2 or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must be a nonempty rank-two array")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def validate_model(model):
    """Return (input width, hidden width) after exact array-shape validation."""
    if type(model) is not dict or set(model) != set(KEYS):
        raise ValueError("model must be a plain dict containing W1, b1, W2, b2")
    _array(model["W1"], "W1")
    hidden, inputs = model["W1"].shape
    _array(model["b1"], "b1", (1, hidden))
    _array(model["W2"], "W2", (hidden, 1))
    _array(model["b2"], "b2", (1, 1))
    return inputs, hidden


def pack(parameters, inputs, hidden):
    """Copy a scalar flat list/tuple into the four array parameter shapes."""
    _positive_integer(inputs, "inputs")
    _positive_integer(hidden, "hidden")
    count = inputs * hidden + 2 * hidden + 1
    if (not isinstance(parameters, (list, tuple)) or len(parameters) != count
            or not all(_finite_scalar(value) for value in parameters)):
        raise ValueError("parameters need the declared count of finite nonboolean Python numbers")
    flat = np.array(parameters, dtype=np.float64)
    offset = inputs * hidden
    # Each component owns its memory; none is a view into caller storage.
    return {"W1": flat[:offset].reshape(hidden, inputs).copy(),
            "b1": flat[offset:offset + hidden].reshape(1, hidden).copy(),
            "W2": flat[offset + hidden:-1].reshape(hidden, 1).copy(),
            "b2": flat[-1:].reshape(1, 1).copy()}


def unpack(model):
    """Copy parameters or same-shaped gradients to a scalar hidden-major list."""
    validate_model(model)
    return np.concatenate([model[key].ravel(order="C") for key in KEYS]).tolist()


def _validate_input(model, x):
    inputs, _ = validate_model(model)
    _array(x, "X")
    if x.shape[1] != inputs:
        raise ValueError(f"X must have input width {inputs}")


def _targets(y, shape):
    _array(y, "y", shape)
    if not np.logical_or(y == 0.0, y == 1.0).all():
        raise ValueError("y must contain only numeric zero or one")


def sigmoid(logits):
    """Stable elementwise sigmoid of a nonempty rank-two float64 array."""
    _array(logits, "logits")
    result = np.empty_like(logits)
    positive = logits >= 0.0
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exponential = np.exp(logits[~positive])
        result[~positive] = exponential / (1.0 + exponential)
    return result


def binary_losses(logits, y):
    """Return individual BCE losses; enforce (N,1), never target broadcasting."""
    _array(logits, "logits")
    if logits.shape[1] != 1:
        raise ValueError("binary logits must have exactly one column")
    _targets(y, logits.shape)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            losses = (np.maximum(logits, 0.0) - logits * y
                      + np.log1p(np.exp(-np.abs(logits))))
    except FloatingPointError as error:
        raise ValueError("nonfinite binary loss arithmetic") from error
    _array(losses, "individual losses", logits.shape)
    return losses


def forward(model, x):
    """Return new preactivation, hidden, and logit arrays for the entire batch."""
    _validate_input(model, x)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            affine = x @ model["W1"].T + model["b1"]
            # Check affine overflow before tanh could conceal it by saturation.
            _array(affine, "hidden preactivation")
            hidden = np.tanh(affine)
            logits = hidden @ model["W2"] + model["b2"]
    except FloatingPointError as error:
        raise ValueError("nonfinite forward arithmetic") from error
    _array(hidden, "hidden activations")
    _array(logits, "logits", (x.shape[0], 1))
    return {"affine": affine, "hidden": hidden, "logits": logits}


def loss_and_gradients(model, x, y):
    """Return a result dict with mean loss, logits, and four gradient arrays."""
    state = forward(model, x)
    _targets(y, (x.shape[0], 1))
    hidden, logits = state["hidden"], state["logits"]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            loss = float(np.mean(binary_losses(logits, y)))
            dz = (sigmoid(logits) - y) / x.shape[0]
            dh = (dz @ model["W2"].T) * (1.0 - hidden * hidden)
            gradient = {"W1": dh.T @ x,
                        "b1": np.sum(dh, axis=0, keepdims=True),
                        "W2": hidden.T @ dz,
                        "b2": np.sum(dz, axis=0, keepdims=True)}
    except FloatingPointError as error:
        raise ValueError("nonfinite loss or backward arithmetic") from error
    if not math.isfinite(loss):
        raise ValueError("mean loss is nonfinite")
    validate_model(gradient)
    return {"loss": loss, "gradient": gradient, "logits": logits}


def step(model, x, y, learning_rate):
    """Return a fresh updated model and the pre-update mean loss."""
    if not _finite_scalar(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive, not a boolean")
    calculated = loss_and_gradients(model, x, y)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            updated = {key: model[key] - learning_rate * calculated["gradient"][key]
                       for key in KEYS}
    except FloatingPointError as error:
        raise ValueError("nonfinite update arithmetic") from error
    validate_model(updated)
    return updated, calculated["loss"]
