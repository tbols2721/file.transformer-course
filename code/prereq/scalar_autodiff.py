# Provenance: OpenAI Astra and Sol-6.1, ~/file.oai on DGX Spark, 2026-10-03..06.
# Source: prereq/research/neural_networks/autodiff/engine.py
# Source SHA-256: 6a09de29b99ee0a85f1c41cc577fb2d8d1846efae141419cb20ca0a6e53463f2
# Integration: see code/prereq/README.md; original retained unchanged.
"""A scalar reverse-mode tape built from lists and immutable tuple records.

Each node is (value, ((earlier_parent_index, local_partial), ...)). Repeated
parent indices are distinct edges. Values and partials are ordinary floats;
the backward pass does not construct a graph for higher-order derivatives.
"""

import math


def finite_number(number):
    try:
        return type(number) in (int, float) and math.isfinite(number)
    except OverflowError:
        return False


def _require_tape(tape):
    if type(tape) is not list:
        raise ValueError("a tape must be a plain list")


def _require_index(tape, index):
    if type(index) is not int or not 0 <= index < len(tape):
        raise ValueError("node index must be an existing nonnegative integer, not a boolean")


def _validate_node(node, index):
    if (type(node) is not tuple or len(node) != 2 or not finite_number(node[0])
            or type(node[1]) is not tuple):
        raise ValueError(f"invalid node record at index {index}")
    for edge in node[1]:
        if (type(edge) is not tuple or len(edge) != 2
                or type(edge[0]) is not int or not 0 <= edge[0] < index
                or not finite_number(edge[1])):
            raise ValueError(f"invalid parent edge at index {index}")


def validate(tape):
    """Validate record types, finite numbers, and strictly earlier parent indices."""
    _require_tape(tape)
    for index, node in enumerate(tape):
        _validate_node(node, index)


def value(tape, index):
    _require_tape(tape)
    _require_index(tape, index)
    _validate_node(tape[index], index)
    return tape[index][0]


def _append(tape, number, edges):
    _require_tape(tape)
    if not finite_number(number) or any(not finite_number(partial) for _, partial in edges):
        raise ValueError("operation produced a nonfinite value or local derivative")
    node = (float(number), tuple((parent, float(partial)) for parent, partial in edges))
    _validate_node(node, len(tape))
    tape.append(node)
    return len(tape) - 1


def leaf(tape, number):
    return _append(tape, number, ())


def add(tape, left, right):
    return _append(tape, value(tape, left) + value(tape, right), ((left, 1), (right, 1)))


def mul(tape, left, right):
    a, b = value(tape, left), value(tape, right)
    return _append(tape, a * b, ((left, b), (right, a)))


def neg(tape, node):
    return _append(tape, -value(tape, node), ((node, -1),))


def exp(tape, node):
    try:
        result = math.exp(value(tape, node))
    except OverflowError as error:
        raise ValueError("exponential value is not finite") from error
    return _append(tape, result, ((node, result),))


def log(tape, node):
    number = value(tape, node)
    if number <= 0:
        raise ValueError("real logarithm requires a positive input")
    return _append(tape, math.log(number), ((node, 1.0 / number),))


def tanh(tape, node):
    result = math.tanh(value(tape, node))
    return _append(tape, result, ((node, 1.0 - result * result),))


def binary_loss(tape, logit, target):
    """Stable BCE primitive with a fixed binary target; d(loss)/d(logit)=sigmoid-y."""
    if not finite_number(target) or target not in (0, 1):
        raise ValueError("binary target must be numeric zero or one, not a boolean")
    z = value(tape, logit)
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    if z >= 0:
        probability = 1.0 / (1.0 + math.exp(-z))
    else:
        exponential = math.exp(z)
        probability = exponential / (1.0 + exponential)
    return _append(tape, loss, ((logit, probability - target),))


def sum_nodes(tape, nodes):
    if not isinstance(nodes, (list, tuple)):
        raise ValueError("node indices must be a list or tuple")
    _require_tape(tape)
    for node in nodes:
        value(tape, node)
    if not nodes:
        return leaf(tape, 0)
    total = nodes[0]
    for node in nodes[1:]:
        total = add(tape, total, node)
    return total


def mean_nodes(tape, nodes):
    if not isinstance(nodes, (list, tuple)) or not nodes:
        raise ValueError("a mean requires a nonempty list or tuple of node indices")
    total = sum_nodes(tape, nodes)
    return mul(tape, total, leaf(tape, 1.0 / len(nodes)))


def backward(tape, output, seed=1.0):
    """Return fresh adjoints of seed*output, propagating only through ancestors.

    Structural validation covers the whole tape, including disconnected records.
    The tape and its stored values/partials are never modified.
    """
    validate(tape)
    _require_index(tape, output)
    if not finite_number(seed):
        raise ValueError("the backward seed must be finite and numeric")
    ancestors, pending = set(), [output]
    while pending:
        node = pending.pop()
        if node in ancestors:
            continue
        ancestors.add(node)
        pending.extend(parent for parent, _ in tape[node][1])
    gradient = [0.0] * len(tape)
    gradient[output] = float(seed)
    for node in range(len(tape) - 1, -1, -1):
        if node not in ancestors:
            continue
        for parent, partial in tape[node][1]:
            updated = gradient[parent] + gradient[node] * partial
            if not math.isfinite(updated):
                raise ValueError("backward accumulation produced a nonfinite derivative")
            gradient[parent] = updated
    return gradient


# Integration-only demonstration: shared graph from NN05, no training.
def main():
    tape = []
    x = leaf(tape, 2)
    q = mul(tape, x, x)
    loss = add(tape, mul(tape, leaf(tape, 3), q), add(tape, q, x))
    first = backward(tape, loss)
    second = backward(tape, loss, seed=2)
    print(f"L = 4*x*x + x at x=2: {value(tape, loss):g}")
    print(f"dL/dx: {first[x]:g}; seed=2: {second[x]:g}")
    assert value(tape, loss) == 18 and first[x] == 17 and second[x] == 34


if __name__ == "__main__":
    main()
