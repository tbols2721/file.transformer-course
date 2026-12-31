"""Exact finite array algebra using immutable rational storage.

An array record is (shape, element_strides, offset, buffer). This transparent
reference enumerates indices; it is not NumPy and makes no performance claim.
"""

from fractions import Fraction as F
from itertools import product
from math import prod


def shape_size(shape):
    if type(shape) is not tuple or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("shape must be a tuple of nonnegative plain integers")
    return prod(shape)


def c_strides(shape):
    shape_size(shape)
    return tuple(prod(shape[k+1:]) for k in range(len(shape)))


def indices(shape):
    shape_size(shape)
    return product(*(range(n) for n in shape))


def validate(array):
    if type(array) is not tuple or len(array) != 4:
        raise ValueError("array must be a four-tuple")
    shape, strides, offset, buffer = array
    size = shape_size(shape)
    if (type(strides) is not tuple or len(strides) != len(shape)
            or any(type(s) is not int or s < 0 for s in strides)):
        raise ValueError("one nonnegative integer element stride is required per axis")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative plain integer")
    if type(buffer) is not tuple or any(type(x) is not F for x in buffer):
        raise ValueError("buffer must be an immutable tuple of Fractions")
    if size:
        last = offset + sum((n-1)*s for n, s in zip(shape, strides, strict=True))
        if last >= len(buffer):
            raise ValueError("view exceeds its storage")
    elif offset > len(buffer):
        raise ValueError("empty view offset exceeds its storage")
    return array


def make(shape, values):
    size = shape_size(shape)
    if type(values) not in (list, tuple) or len(values) != size:
        raise ValueError("values must be a list or tuple with exactly shape_size entries")
    if any(type(x) not in (int, F) for x in values):
        raise ValueError("exact integer or Fraction values required; booleans are rejected")
    return validate((shape, c_strides(shape), 0, tuple(F(x) for x in values)))


def _get(array, index):
    shape, strides, offset, buffer = array
    return buffer[offset + sum(i*s for i, s in zip(index, strides, strict=True))]


def get(array, index):
    validate(array)
    shape = array[0]
    if (type(index) is not tuple or len(index) != len(shape)
            or any(type(i) is not int or not 0 <= i < n
                   for i, n in zip(index, shape, strict=True))):
        raise ValueError("index must contain one in-range plain integer per axis")
    return _get(array, index)


def values(array):
    validate(array)
    return tuple(_get(array, index) for index in indices(array[0]))


def materialize(array):
    return make(validate(array)[0], values(array))


def reshape(array, shape):
    validate(array)
    if shape_size(shape) != shape_size(array[0]):
        raise ValueError("reshape must preserve the element count")
    # This API deliberately materializes logical C-order, even for a view.
    return make(shape, values(array))


def transpose(array, axes=None):
    shape, strides, offset, buffer = validate(array)
    if axes is None:
        axes = tuple(reversed(range(len(shape))))
    if (type(axes) is not tuple or len(axes) != len(shape)
            or any(type(k) is not int for k in axes)
            or set(axes) != set(range(len(shape)))):
        raise ValueError("axes must be a permutation of the axis numbers")
    return validate((tuple(shape[k] for k in axes), tuple(strides[k] for k in axes), offset, buffer))


def broadcast_shape(left, right):
    shape_size(left)
    shape_size(right)
    rank = max(len(left), len(right))
    left = (1,)*(rank-len(left)) + left
    right = (1,)*(rank-len(right)) + right
    result = []
    for a, b in zip(left, right, strict=True):
        if a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        else:
            raise ValueError("incompatible broadcast axes")
    return tuple(result)


def broadcast_to(array, shape):
    old, strides, offset, buffer = validate(array)
    shape_size(shape)
    if len(shape) < len(old) or broadcast_shape(old, shape) != shape:
        raise ValueError("target is not a broadcast expansion of this array")
    added = len(shape)-len(old)
    padded_shape, padded_strides = (1,)*added+old, (0,)*added+strides
    expanded_strides = tuple(0 if a == 1 and b != 1 else s
                             for a, b, s in zip(padded_shape, shape, padded_strides, strict=True))
    return validate((shape, expanded_strides, offset, buffer))


def _binary(left, right, multiply):
    validate(left)
    validate(right)
    shape = broadcast_shape(left[0], right[0])
    a, b = broadcast_to(left, shape), broadcast_to(right, shape)
    result = []
    for index in indices(shape):
        x, y = _get(a, index), _get(b, index)
        result.append(x*y if multiply else x+y)
    return make(shape, result)


def add(left, right):
    return _binary(left, right, False)


def multiply(left, right):
    return _binary(left, right, True)


def _axes(shape, axes, keepdims):
    if type(keepdims) is not bool:
        raise ValueError("keepdims must be a boolean")
    if (type(axes) is not tuple or any(type(k) is not int or not 0 <= k < len(shape) for k in axes)
            or len(set(axes)) != len(axes)):
        raise ValueError("axes must be distinct nonnegative axis numbers")
    return tuple(1 if k in axes else n for k, n in enumerate(shape)) if keepdims else tuple(
        n for k, n in enumerate(shape) if k not in axes)


def sum_axes(array, axes, keepdims=False):
    validate(array)
    shape = _axes(array[0], axes, keepdims)
    totals = {index: F(0) for index in indices(shape)}
    for index in indices(array[0]):
        target = tuple(0 if k in axes else i for k, i in enumerate(index)) if keepdims else tuple(
            i for k, i in enumerate(index) if k not in axes)
        totals[target] += _get(array, index)
    return make(shape, [totals[index] for index in indices(shape)])


def mean_axes(array, axes, keepdims=False):
    validate(array)
    _axes(array[0], axes, keepdims)
    divisor = prod(array[0][k] for k in axes)
    if divisor == 0:
        raise ValueError("mean over an empty reduction domain is undefined")
    total = sum_axes(array, axes, keepdims)
    return make(total[0], [x/divisor for x in values(total)])


def broadcast_pullback(gradient, source_shape):
    validate(gradient)
    shape_size(source_shape)
    if len(source_shape) > len(gradient[0]) or broadcast_shape(source_shape, gradient[0]) != gradient[0]:
        raise ValueError("source shape cannot broadcast to the gradient shape")
    added = len(gradient[0])-len(source_shape)
    totals = {index: F(0) for index in indices(source_shape)}
    for index in indices(gradient[0]):
        source = tuple(0 if n == 1 else index[added+k] for k, n in enumerate(source_shape))
        totals[source] += _get(gradient, index)
    return make(source_shape, [totals[index] for index in indices(source_shape)])


def matmul(left, right):
    validate(left)
    validate(right)
    if len(left[0]) != 2 or len(right[0]) != 2 or left[0][1] != right[0][0]:
        raise ValueError("matmul requires two matrices with matching inner dimensions")
    rows, inner = left[0]
    columns = right[0][1]
    return make((rows, columns), [sum((_get(left, (i, k))*_get(right, (k, j))
                                      for k in range(inner)), F(0))
                                  for i in range(rows) for j in range(columns)])


def matmul_pullback(left, right, gradient):
    validate(left)
    validate(right)
    validate(gradient)
    if (len(left[0]) != 2 or len(right[0]) != 2 or left[0][1] != right[0][0]
            or gradient[0] != (left[0][0], right[0][1])):
        raise ValueError("matmul gradient must have the exact product shape")
    return matmul(gradient, transpose(right)), matmul(transpose(left), gradient)


def inner(left, right):
    validate(left)
    validate(right)
    if left[0] != right[0]:
        raise ValueError("inner product requires identical shapes, without broadcasting")
    return sum((x*y for x, y in zip(values(left), values(right), strict=True)), F(0))
