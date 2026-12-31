"""Owned datasets, minibatch state, sealed selection, and one-use evaluation."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HIDDEN, PARAMETER_COUNT = 8, 33
COORDINATES = tuple(value / 32 for value in range(-32, 33) if value)
_SELECTION_TOKEN = object()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ad = _load(ROOT / "research/neural_networks/array_autodiff/engine.py", "heldout_array_tape")
net = _load(ROOT / "research/neural_networks/arrays/network.py", "heldout_manual_network")
adam = _load(ROOT / "documents/02_adam/adam.py", "heldout_adam")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("integer is outside the declared nonboolean domain")
    return value


class Dataset:
    """A role and draw identities accompany copied arrays; equal rows may recur."""

    def __init__(self, role, x, y):
        if type(role) is not str or role not in ("train", "validation", "test"):
            raise ValueError("unknown dataset role")
        for value in (x, y):
            if type(value) is not np.ndarray or value.dtype != np.dtype("float64") or not np.isfinite(value).all():
                raise ValueError("dataset arrays must be finite plain float64 arrays")
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 2 or y.shape != (x.shape[0], 1):
            raise ValueError("require nonempty X(N,2), y(N,1)")
        if not np.logical_or(y == 0, y == 1).all():
            raise ValueError("targets must be binary")
        self._role, self._x, self._y = role, x.copy(), y.copy()
        self._x.flags.writeable = self._y.flags.writeable = False
        self._ids = tuple(f"{role}:{i}" for i in range(len(x)))
        self._digest = digest(self.record())

    @property
    def role(self):
        return self._role

    @property
    def size(self):
        return len(self._ids)

    @property
    def sha256(self):
        return self._digest

    def record(self):
        return {"role": self._role, "row_ids": list(self._ids), "x": self._x.tolist(), "y": self._y.tolist()}

    def arrays(self, required_role):
        if self.role != required_role:
            raise ValueError("dataset role is inappropriate for this operation")
        return self._x.copy(), self._y.copy()

    def training_batch(self, indices):
        if self.role != "train":
            raise ValueError("only training rows may supply gradients")
        if (type(indices) is not list or not indices or any(type(i) is not int or not 0 <= i < self.size for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("batch indices must be distinct in-range integers")
        return self._x[indices].copy(), self._y[indices].copy()


def generate(role, count, seed):
    integer(count, 1)
    integer(seed)
    rng = random.Random(seed)
    x = np.array([[rng.choice(COORDINATES), rng.choice(COORDINATES)] for _ in range(count)], dtype=np.float64)
    y = ((x[:, :1] * x[:, 1:]) > 0).astype(np.float64)
    return Dataset(role, x, y)


def initial_parameters(seed=4301):
    rng = random.Random(integer(seed))
    values = ([rng.uniform(-1, 1) / math.sqrt(2) for _ in range(2 * HIDDEN)] + [0.] * HIDDEN
              + [rng.uniform(-1, 1) / math.sqrt(HIDDEN) for _ in range(HIDDEN)] + [0.])
    return np.array(values, dtype=np.float64)


def _model(parameters):
    parameters = adam.vector(parameters, (PARAMETER_COUNT,))
    return net.pack(parameters.tolist(), 2, HIDDEN)


def loss_gradient(parameters, x, y):
    """Principal gradient route: a fresh delivered array tape for this batch."""
    model = _model(parameters)
    tape = ad.Tape()
    inputs = tape.leaf(x)
    nodes = [tape.leaf(model[key]) for key in net.KEYS]
    w1, b1, w2, b2 = nodes
    hidden = tape.tanh(tape.add(tape.matmul(inputs, tape.transpose(w1)), b1))
    logits = tape.add(tape.matmul(hidden, w2), b2)
    loss = tape.mean(tape.binary_loss(logits, y))
    gradients = tape.backward(loss)
    return {"loss": float(tape.value(loss)),
            "gradient": np.concatenate([gradients[node].ravel() for node in nodes])}


def manual_loss_gradient(parameters, x, y):
    result = net.loss_and_gradients(_model(parameters), x, y)
    return {"loss": result["loss"], "gradient": np.array(net.unpack(result["gradient"]), dtype=np.float64)}


def evaluate(parameters, data, required_role):
    if type(data) is not Dataset:
        raise ValueError("expected an owned dataset")
    x, y = data.arrays(required_role)
    logits = net.forward(_model(parameters), x)["logits"]
    losses = net.binary_losses(logits, y)
    predictions = (logits >= 0).astype(np.float64)
    errors = predictions != y
    count = int(errors.sum())
    mean = adam.number(float(np.mean(losses)))
    return {"metrics": {"n": data.size, "mean_bce": mean, "error_count": count,
                        "error_rate": count / data.size, "accuracy": (data.size - count) / data.size},
            "logits": logits.ravel().tolist(), "predictions": predictions.ravel().tolist(),
            "errors": errors.ravel().tolist()}


class EpochSampler:
    """Retain every row; own both the current permutation and future RNG state."""

    def __init__(self, rows, batch_size, seed):
        self.rows, self.batch_size = integer(rows, 1), integer(batch_size, 1)
        self.epoch, self.cursor = 0, 0
        self._rng = random.Random(integer(seed))
        self.order = list(range(rows))
        self._rng.shuffle(self.order)

    @property
    def completed_epochs(self):
        return self.epoch + int(self.cursor == self.rows)

    @property
    def steps_taken(self):
        per_epoch = (self.rows + self.batch_size - 1) // self.batch_size
        return self.epoch * per_epoch + (self.cursor + self.batch_size - 1) // self.batch_size

    def take(self):
        if self.cursor == self.rows:
            self.epoch += 1
            self.cursor = 0
            self.order = list(range(self.rows))
            self._rng.shuffle(self.order)
        end = min(self.rows, self.cursor + self.batch_size)
        indices = self.order[self.cursor:end]
        self.cursor = end
        return indices

    def state_dict(self):
        rng = self._rng.getstate()
        return {"schema": "epoch_sampler_v1", "rows": self.rows, "batch_size": self.batch_size,
                "epoch": self.epoch, "cursor": self.cursor, "order": list(self.order),
                "rng_state": [rng[0], list(rng[1]), rng[2]]}

    @classmethod
    def from_state_dict(cls, state):
        keys = {"schema", "rows", "batch_size", "epoch", "cursor", "order", "rng_state"}
        if type(state) is not dict or set(state) != keys or state["schema"] != "epoch_sampler_v1":
            raise ValueError("invalid sampler schema")
        rows, batch = integer(state["rows"], 1), integer(state["batch_size"], 1)
        epoch, cursor = integer(state["epoch"]), integer(state["cursor"])
        if cursor > rows or (cursor != rows and cursor % batch != 0):
            raise ValueError("sampler cursor must lie at a batch boundary")
        order = state["order"]
        if type(order) is not list or any(type(i) is not int for i in order) or sorted(order) != list(range(rows)):
            raise ValueError("sampler order must be an exact row permutation")
        rng = state["rng_state"]
        if (type(rng) is not list or len(rng) != 3 or type(rng[0]) is not int or rng[0] != 3
                or type(rng[1]) is not list or len(rng[1]) != 625 or rng[2] is not None
                or any(type(i) is not int or not 0 <= i < 2 ** 32 for i in rng[1][:-1])
                or type(rng[1][-1]) is not int or not 0 <= rng[1][-1] <= 624):
            raise ValueError("invalid shuffle RNG state")
        result = cls.__new__(cls)
        result.rows, result.batch_size, result.epoch, result.cursor, result.order = rows, batch, epoch, cursor, list(order)
        result._rng = random.Random(0)
        result._rng.setstate((rng[0], tuple(rng[1]), rng[2]))
        return result


class Trainer:
    """A role-checked atomic update; checkpointing does not require old log rows."""

    def __init__(self, data, alpha, epochs=60, batch_size=32, shuffle_seed=5401, parameters=None):
        if type(data) is not Dataset or data.role != "train":
            raise ValueError("trainer requires train-role data")
        self._data, self._epochs = data, integer(epochs, 1)
        self._sampler = EpochSampler(data.size, batch_size, shuffle_seed)
        parameters = initial_parameters() if parameters is None else parameters
        self._optimizer = adam.Adam(adam.vector(parameters, (PARAMETER_COUNT,)), alpha=alpha)
        self._online_sum, self._online_count = 0., 0

    @property
    def done(self):
        return self._sampler.completed_epochs == self._epochs

    @property
    def parameters(self):
        return self._optimizer.parameters

    def step(self):
        if self.done:
            raise StopIteration("all declared epochs are complete")
        sampler = EpochSampler.from_state_dict(self._sampler.state_dict())
        optimizer = adam.Adam.from_state_dict(self._optimizer.state_dict())
        indices = sampler.take()
        x, y = self._data.training_batch(indices)
        calculated = loss_gradient(optimizer.parameters, x, y)
        optimizer.step(calculated["gradient"])
        count = self._online_count + len(indices)
        total = adam.number(self._online_sum + len(indices) * calculated["loss"])
        row = {"step": optimizer.state_dict()["t"], "epoch": sampler.epoch + 1, "indices": indices,
               "batch_size": len(indices), "batch_mean_bce": calculated["loss"], "epoch_end": None}
        if sampler.cursor == sampler.rows:
            if count != self._data.size:
                raise ValueError("epoch accounting does not cover every row")
            row["epoch_end"] = {"online_mean_bce": total / count,
                                "fixed_parameter_metrics": evaluate(optimizer.parameters, self._data, "train")["metrics"]}
            count, total = 0, 0.
        self._sampler, self._optimizer = sampler, optimizer
        self._online_count, self._online_sum = count, total
        return row

    def state_dict(self):
        return {"schema": "minibatch_trainer_v1", "dataset_sha256": self._data.sha256, "epochs": self._epochs,
                "sampler": self._sampler.state_dict(), "optimizer": self._optimizer.state_dict(),
                "online_count": self._online_count, "online_sum": self._online_sum}

    @classmethod
    def from_state_dict(cls, state, data):
        keys = {"schema", "dataset_sha256", "epochs", "sampler", "optimizer", "online_count", "online_sum"}
        if (type(state) is not dict or set(state) != keys or state["schema"] != "minibatch_trainer_v1"
                or type(data) is not Dataset or data.role != "train" or state["dataset_sha256"] != data.sha256):
            raise ValueError("invalid trainer schema or training data identity")
        epochs = integer(state["epochs"], 1)
        sampler = EpochSampler.from_state_dict(state["sampler"])
        optimizer = adam.Adam.from_state_dict(state["optimizer"])
        count, total = integer(state["online_count"]), adam.number(state["online_sum"])
        expected_count = sampler.cursor if sampler.cursor != sampler.rows else 0
        if (sampler.rows != data.size or sampler.epoch >= epochs or optimizer.parameters.shape != (PARAMETER_COUNT,)
                or optimizer.state_dict()["t"] != sampler.steps_taken or count != expected_count
                or total < 0 or (count == 0 and total != 0)):
            raise ValueError("trainer/optimizer/sampler state is inconsistent")
        result = cls.__new__(cls)
        result._data, result._epochs, result._sampler, result._optimizer = data, epochs, sampler, optimizer
        result._online_count, result._online_sum = count, total
        return result


def audit_coverage(rows, count, batch_size, epochs):
    integer(count, 1)
    integer(batch_size, 1)
    integer(epochs, 1)
    if type(rows) is not list or len(rows) != epochs * ((count + batch_size - 1) // batch_size):
        raise ValueError("wrong number of batch records")
    for epoch in range(1, epochs + 1):
        batches = [row for row in rows if row["epoch"] == epoch]
        flat = [i for row in batches for i in row["indices"]]
        expected_sizes = [min(batch_size, count - start) for start in range(0, count, batch_size)]
        if ([len(row["indices"]) for row in batches] != expected_sizes or sorted(flat) != list(range(count))
                or any(type(i) is not int for i in flat)):
            raise ValueError("epoch must cover every row exactly once, including the short batch")
    return True


class SealedSelection:
    def __init__(self, payload, token):
        if token is not _SELECTION_TOKEN:
            raise ValueError("only completed validation selection may seal a model")
        self._bytes = canonical(payload)
        self._token = token

    @property
    def sha256(self):
        return hashlib.sha256(self._bytes).hexdigest()

    def record(self):
        return json.loads(self._bytes)

    @property
    def parameters(self):
        return adam.Adam.from_state_dict(self.record()["checkpoint"]["optimizer"]).parameters


def select_candidate(train, validation, candidates):
    if type(validation) is not Dataset or validation.role != "validation":
        raise ValueError("selection requires validation-role data, never test data")
    if type(candidates) is not list or not candidates:
        raise ValueError("a fixed nonempty candidate list is required")
    names, records, states = set(), [], []
    for candidate in candidates:
        if type(candidate) is not dict or set(candidate) != {"name", "checkpoint"}:
            raise ValueError("invalid candidate record")
        name = candidate["name"]
        if type(name) is not str or not name or name in names:
            raise ValueError("candidate names must be unique nonempty strings")
        names.add(name)
        trainer = Trainer.from_state_dict(candidate["checkpoint"], train)
        if not trainer.done:
            raise ValueError("selection requires completed training checkpoints")
        state = trainer.state_dict()
        metrics = evaluate(trainer.parameters, validation, "validation")["metrics"]
        records.append({"name": name, "alpha": state["optimizer"]["alpha"], "validation": metrics,
                        "checkpoint_sha256": digest(state)})
        states.append(state)
    winner = min(range(len(records)), key=lambda i: records[i]["validation"]["mean_bce"])
    payload = {"schema": "sealed_selection_v1", "rule": "lowest final validation mean BCE; declaration order breaks exact ties",
               "validation_sha256": validation.sha256, "candidates": records, "winner_index": winner,
               "winner": records[winner]["name"], "checkpoint": states[winner]}
    return SealedSelection(payload, _SELECTION_TOKEN)


def hoeffding_error_interval(errors, count, delta=.05):
    integer(count, 1)
    integer(errors)
    delta = adam.number(delta)
    if errors > count or not 0 < delta < 1:
        raise ValueError("invalid error count or failure probability")
    radius = math.sqrt(math.log(2 / delta) / (2 * count))
    estimate = errors / count
    return {"delta": delta, "radius": radius, "lower": max(0., estimate - radius),
            "upper": min(1., estimate + radius), "assumption": "fixed selected classifier; fresh iid Bernoulli test errors"}


class TestEvaluator:
    def __init__(self, factory):
        if not callable(factory):
            raise ValueError("a delayed test factory is required")
        self._factory, self._used, self._calls = factory, False, 0

    @property
    def factory_calls(self):
        return self._calls

    def evaluate(self, selected):
        if type(selected) is not SealedSelection or selected._token is not _SELECTION_TOKEN:
            raise ValueError("test access requires a sealed completed selection")
        if self._used:
            raise ValueError("the test evaluator has already been used")
        self._used = True  # Even a failed factory/evaluation consumes the attempt.
        trace = ["selection_seal_verified", "test_factory_called"]
        self._calls += 1
        data = self._factory()
        result = evaluate(selected.parameters, data, "test")
        trace.append("selected_model_scored")
        result.update({"selection_sha256": selected.sha256, "dataset": data.record(), "dataset_sha256": data.sha256,
                       "access_trace": trace, "factory_calls": self._calls,
                       "hoeffding_error_interval": hoeffding_error_interval(result["metrics"]["error_count"], data.size)})
        return result
