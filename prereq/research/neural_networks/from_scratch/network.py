"""A dense tanh network with one binary logit and explicit averaged gradients.

Parameter order: hidden-major input weights, hidden biases, output weights,
output bias. Pure Python; no autodiff or numerical differentiation in training.
"""

from dataclasses import dataclass
import math
import random


XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0),
       ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def sigmoid(z):
    """Branch to avoid exp of a large positive value."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def binary_loss(z, y):
    """BCE from a finite logit; avoids log(sigmoid(z)) near saturation."""
    if not finite_number(z) or not finite_number(y) or y not in (0.0, 1.0):
        raise ValueError("loss requires a finite logit and a binary target")
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


@dataclass
class Network:
    inputs: int
    hidden: int
    parameters: list

    def __post_init__(self):
        if type(self.inputs) is not int or self.inputs < 1:
            raise ValueError("inputs must be a positive integer")
        if type(self.hidden) is not int or self.hidden < 1:
            raise ValueError("hidden must be a positive integer")
        if (len(self.parameters) != self.inputs * self.hidden + 2 * self.hidden + 1
                or not all(finite_number(p) for p in self.parameters)):
            raise ValueError("wrong parameter count or nonfinite parameters")
        self.parameters = list(self.parameters)

    @classmethod
    def initialize(cls, inputs=2, hidden=4, seed=0):
        if type(inputs) is not int or inputs < 1 or type(hidden) is not int or hidden < 1:
            raise ValueError("network dimensions must be positive integers")
        rng = random.Random(seed)
        weights = [rng.uniform(-1, 1) / math.sqrt(inputs)
                   for _ in range(inputs * hidden)]
        biases = [0.0] * hidden
        output = [rng.uniform(-1, 1) / math.sqrt(hidden) for _ in range(hidden)]
        return cls(inputs, hidden, weights + biases + output + [0.0])

    def forward(self, x):
        """Return cached hidden values and logit for one example."""
        if len(x) != self.inputs or not all(finite_number(v) for v in x):
            raise ValueError("input must have the stated width and finite values")
        d, h, p = self.inputs, self.hidden, self.parameters
        hidden_values = []
        for j in range(h):
            a = p[d * h + j]
            for k in range(d):
                a += p[j * d + k] * x[k]
            hidden_values.append(math.tanh(a))
        z = p[-1]
        for j in range(h):
            z += p[d * h + h + j] * hidden_values[j]
        if not math.isfinite(z):
            raise ValueError("nonfinite forward result")
        return hidden_values, z

    def loss_and_gradients(self, examples):
        """Mean binary loss and d(mean loss)/d(each parameter)."""
        if not examples:
            raise ValueError("training data must be nonempty")
        d, h, p = self.inputs, self.hidden, self.parameters
        gradient = [0.0] * len(p)
        loss = 0.0
        for x, y in examples:
            if not finite_number(y) or y not in (0.0, 1.0):
                raise ValueError("targets must be binary numbers")
            hidden_values, z = self.forward(x)
            loss += binary_loss(z, y)
            delta = sigmoid(z) - y
            gradient[-1] += delta
            for j in range(h):
                output_index = d * h + h + j
                gradient[output_index] += delta * hidden_values[j]
                hidden_delta = delta * p[output_index] * (1 - hidden_values[j]**2)
                gradient[d * h + j] += hidden_delta
                for k in range(d):
                    gradient[j * d + k] += hidden_delta * x[k]
        n = len(examples)
        mean_loss = loss / n
        mean_gradient = [value / n for value in gradient]
        if not math.isfinite(mean_loss) or not all(math.isfinite(g) for g in mean_gradient):
            raise ValueError("nonfinite loss or gradient")
        return mean_loss, mean_gradient

    def step(self, examples, learning_rate):
        if not finite_number(learning_rate) or learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        loss, gradient = self.loss_and_gradients(examples)
        updated = [p - learning_rate * g for p, g in zip(self.parameters, gradient)]
        if not all(math.isfinite(p) for p in updated):
            raise ValueError("update produced nonfinite parameters")
        self.parameters = updated
        return loss


def gradient_check(network, examples, epsilon=1e-6):
    """Central differences at every parameter; restore state even on failure."""
    if not finite_number(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    _, analytical = network.loss_and_gradients(examples)
    errors = []
    for index, value in enumerate(network.parameters):
        try:
            network.parameters[index] = value + epsilon
            plus = network.loss_and_gradients(examples)[0]
            network.parameters[index] = value - epsilon
            minus = network.loss_and_gradients(examples)[0]
        finally:
            network.parameters[index] = value
        numerical = (plus - minus) / (2 * epsilon)
        errors.append(abs(numerical - analytical[index]))
    return max(errors), errors


def checkpoint(network, steps, learning_rate, seed):
    return {"schema": 1, "task": "xor_full_batch_v1", "inputs": network.inputs,
            "hidden": network.hidden, "parameters": list(network.parameters),
            "completed_steps": steps, "learning_rate": learning_rate, "seed": seed}


def restore(record):
    if (type(record.get("schema")) is not int or record["schema"] != 1
            or record.get("task") != "xor_full_batch_v1"
            or type(record.get("completed_steps")) is not int
            or record["completed_steps"] < 0
            or not finite_number(record.get("learning_rate"))
            or record["learning_rate"] <= 0 or type(record.get("seed")) is not int
            or type(record.get("inputs")) is not int or record["inputs"] != 2
            or not isinstance(record.get("parameters"), list)):
        raise ValueError("invalid XOR checkpoint metadata")
    try:
        return Network(record["inputs"], record["hidden"], record["parameters"])
    except (KeyError, TypeError) as error:
        raise ValueError("invalid network checkpoint") from error
