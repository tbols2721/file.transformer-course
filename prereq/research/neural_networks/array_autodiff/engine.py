"""Owned float64 array tape with explicit first-order vector-Jacobian products."""

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass(frozen=True)
class Node:
    """Opaque graph handle. Its owner identity prevents cross-tape operations."""
    index: int
    _owner: object = field(repr=False)


@dataclass(frozen=True)
class _Record:
    value: np.ndarray
    parents: tuple
    pullback: object


def _require_array(value, name="value", shape=None):
    if type(value) is not np.ndarray or value.dtype != np.dtype("float64"):
        raise ValueError(f"{name} must be a plain float64 ndarray")
    if any(size == 0 for size in value.shape):
        raise ValueError(f"{name} cannot have an empty axis")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} requires shape {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")


def _owned(value):
    result = np.array(value, dtype=np.float64, copy=True, order="C")
    _require_array(result)
    result.flags.writeable = False
    return result


def _numeric(function):
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            result = function()
        return _owned(result)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("nonfinite array arithmetic") from error


def _unbroadcast(gradient, shape):
    """Add all output-coordinate contributions reusing each parent coordinate."""
    while gradient.ndim > len(shape):
        gradient = np.sum(gradient, axis=0, dtype=np.float64)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True, dtype=np.float64)
    gradient = np.array(gradient, dtype=np.float64, copy=True)
    _require_array(gradient, "unbroadcast adjoint", shape)
    return gradient


def _axes(axis, rank):
    if axis is None:
        return tuple(range(rank))
    if type(axis) is int:
        axis = (axis,)
    if type(axis) is not tuple or any(type(a) is not int for a in axis):
        raise ValueError("axis must be None, a nonboolean integer, or a tuple of integers")
    normalized = tuple(a + rank if a < 0 else a for a in axis)
    if any(not 0 <= a < rank for a in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("axes must exist and be unique after normalization")
    return tuple(sorted(normalized))


def _sigmoid(value):
    result = np.empty_like(value)
    positive = value >= 0
    result[positive] = 1 / (1 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    result[~positive] = exponential / (1 + exponential)
    return result


class Tape:
    """Append-only public graph; internal snapshots are never exposed by the API."""

    def __init__(self):
        self._owner = object()
        self._records = []

    @property
    def size(self):
        return len(self._records)

    def _record(self, node):
        if (type(node) is not Node or node._owner is not self._owner
                or type(node.index) is not int or not 0 <= node.index < self.size):
            raise ValueError("node must be an existing handle owned by this tape")
        return self._records[node.index]

    def _append(self, value, parents=(), pullback=None):
        snapshot = _owned(value)
        indices = tuple(parent.index for parent in parents)
        for parent in parents:
            self._record(parent)
        node = Node(self.size, self._owner)
        self._records.append(_Record(snapshot, indices, pullback))
        return node

    def leaf(self, value):
        _require_array(value, "leaf")
        return self._append(value)

    def value(self, node):
        return self._record(node).value.copy()

    def _binary(self, left, right, kind):
        a, b = self._record(left).value, self._record(right).value
        if kind == "add":
            value = _numeric(lambda: a + b)
            rule = lambda g: (_unbroadcast(g, a.shape), _unbroadcast(g, b.shape))
        elif kind == "sub":
            value = _numeric(lambda: a - b)
            rule = lambda g: (_unbroadcast(g, a.shape), _unbroadcast(-g, b.shape))
        else:
            value = _numeric(lambda: a * b)
            rule = lambda g: (_unbroadcast(g * b, a.shape), _unbroadcast(g * a, b.shape))
        return self._append(value, (left, right), rule)

    def add(self, left, right):
        return self._binary(left, right, "add")

    def sub(self, left, right):
        return self._binary(left, right, "sub")

    def mul(self, left, right):
        return self._binary(left, right, "mul")

    def neg(self, node):
        value = _numeric(lambda: -self._record(node).value)
        return self._append(value, (node,), lambda g: (-g,))

    def tanh(self, node):
        value = _numeric(lambda: np.tanh(self._record(node).value))
        factor = _numeric(lambda: 1.0 - value * value)
        return self._append(value, (node,), lambda g: (g * factor,))

    def exp(self, node):
        value = _numeric(lambda: np.exp(self._record(node).value))
        return self._append(value, (node,), lambda g: (g * value,))

    def log(self, node):
        value = self._record(node).value
        if np.any(value <= 0):
            raise ValueError("log requires strictly positive values")
        result = _numeric(lambda: np.log(value))
        factor = _numeric(lambda: 1.0 / value)
        return self._append(result, (node,), lambda g: (g * factor,))

    def _reduce(self, node, axis, keepdims, average):
        value = self._record(node).value
        if type(keepdims) is not bool:
            raise ValueError("keepdims must be a bool")
        axes = _axes(axis, value.ndim)
        count = math.prod(value.shape[a] for a in axes)
        operation = np.mean if average else np.sum
        result = _numeric(lambda: operation(value, axis=axes, keepdims=keepdims, dtype=np.float64))

        def pullback(g):
            expanded = g
            if not keepdims:
                for a in axes:
                    expanded = np.expand_dims(expanded, a)
            full = np.broadcast_to(expanded, value.shape)
            return (full / count if average else full,)

        return self._append(result, (node,), pullback)

    def sum(self, node, axis=None, keepdims=False):
        return self._reduce(node, axis, keepdims, False)

    def mean(self, node, axis=None, keepdims=False):
        return self._reduce(node, axis, keepdims, True)

    def transpose(self, node):
        value = self._record(node).value
        if value.ndim != 2:
            raise ValueError("transpose is restricted to rank two")
        return self._append(value.T, (node,), lambda g: (g.T,))

    def matmul(self, left, right):
        a, b = self._record(left).value, self._record(right).value
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("matmul requires compatible rank-two matrices")
        value = _numeric(lambda: a @ b)
        return self._append(value, (left, right), lambda g: (g @ b.T, a.T @ g))

    def binary_loss(self, logits, targets):
        value = self._record(logits).value
        if value.ndim != 2 or value.shape[1] != 1:
            raise ValueError("binary logits must have shape (N,1)")
        _require_array(targets, "targets", value.shape)
        if not np.logical_or(targets == 0, targets == 1).all():
            raise ValueError("targets must be numeric zero or one")
        fixed = _owned(targets)
        result = _numeric(lambda: np.maximum(value, 0) - value * fixed
                          + np.log1p(np.exp(-np.abs(value))))
        factor = _numeric(lambda: _sigmoid(value) - fixed)
        return self._append(result, (logits,), lambda g: (g * factor,))

    def backward(self, output, seed=None):
        value = self._record(output).value
        if seed is None:
            if value.shape != ():
                raise ValueError("non-scalar output requires an exact-shape seed")
            seed = np.array(1.0, dtype=np.float64)
        elif value.shape == () and type(seed) in (int, float):
            try:
                if not math.isfinite(seed):
                    raise ValueError("seed must be finite")
                seed = np.array(seed, dtype=np.float64)
            except OverflowError as error:
                raise ValueError("scalar seed is not representable") from error
        _require_array(seed, "seed", value.shape)
        initial = _owned(seed)
        ancestors, pending = set(), [output.index]
        while pending:
            index = pending.pop()
            if index not in ancestors:
                ancestors.add(index)
                pending.extend(self._records[index].parents)
        adjoints = [np.zeros_like(record.value) for record in self._records]
        adjoints[output.index] = initial.copy()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                for index in range(self.size - 1, -1, -1):
                    if index not in ancestors:
                        continue
                    record = self._records[index]
                    if not record.parents:
                        continue
                    contributions = record.pullback(adjoints[index])
                    if len(contributions) != len(record.parents):
                        raise ValueError("invalid pullback edge count")
                    for parent, contribution in zip(record.parents, contributions):
                        contribution = np.array(contribution, dtype=np.float64, copy=True)
                        _require_array(contribution, "pullback", self._records[parent].value.shape)
                        # Repeated parent indices remain repeated contributions.
                        updated = np.array(adjoints[parent] + contribution, dtype=np.float64, copy=True)
                        _require_array(updated, "accumulated adjoint", self._records[parent].value.shape)
                        adjoints[parent] = updated
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("nonfinite backward arithmetic") from error
        return {Node(i, self._owner): gradient.copy() for i, gradient in enumerate(adjoints)}
