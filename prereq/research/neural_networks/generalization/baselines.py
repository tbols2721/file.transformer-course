"""Two train-only reference procedures, frozen before held-out evaluation."""

import math

import numpy as np

import learning as learn


def affine_loss_gradient(parameters, x, y):
    parameters = learn.adam.vector(parameters, (3,))
    # Reuse the dataset boundary checks, but do not treat this temporary object
    # as evidence of a caller's data provenance. fit() enforces its role first.
    checked = learn.Dataset("train", x, y)
    x, y = checked.arrays("train")
    logits = x @ parameters[:2, None] + parameters[2]
    losses = learn.net.binary_losses(logits, y)
    dz = (learn.net.sigmoid(logits) - y) / checked.size
    gradient = np.concatenate(((x.T @ dz).ravel(), [float(dz.sum())]))
    return {"loss": float(losses.mean()), "gradient": learn.adam.vector(gradient, (3,))}


def fit(train, epochs=60, batch_size=32, shuffle_seed=5401):
    if type(train) is not learn.Dataset or train.role != "train":
        raise ValueError("baselines must be fitted on training data only")
    learn.integer(epochs, 1)
    x, y = train.arrays("train")
    positive = int(y.sum())
    p = (positive + 1) / (train.size + 2)
    constant = {"kind": "smoothed_training_frequency", "positive_rows": positive,
                "training_rows": train.size, "p": p, "logit": math.log(p / (1 - p))}
    optimizer = learn.adam.Adam(np.zeros(3, dtype=np.float64), alpha=.01)
    sampler = learn.EpochSampler(train.size, batch_size, shuffle_seed)
    trace = []
    while sampler.completed_epochs < epochs:
        indices = sampler.take()
        xb, yb = train.training_batch(indices)
        calculated = affine_loss_gradient(optimizer.parameters, xb, yb)
        step = optimizer.step(calculated["gradient"])
        trace.append({"step": step["t"], "epoch": sampler.epoch + 1, "indices": indices,
                      "batch_size": len(indices), "batch_mean_bce": calculated["loss"]})
    learn.audit_coverage(trace, train.size, batch_size, epochs)
    record = {"schema": "frozen_baselines_v1", "training_sha256": train.sha256,
              "constant": constant,
              "affine": {"kind": "affine_logistic", "checkpoint": optimizer.state_dict(),
                         "sampler": sampler.state_dict(), "epochs": epochs, "trace": trace}}
    return learn.canonical(record)


def score(frozen, data, required_role):
    """Bytes make the normal workflow snapshot immutable, not tamper-proof."""
    import json

    if type(frozen) is not bytes:
        raise ValueError("baselines must be frozen JSON bytes")
    record = json.loads(frozen)
    if record["schema"] != "frozen_baselines_v1":
        raise ValueError("unknown baseline schema")
    x, y = data.arrays(required_role)
    theta = learn.adam.Adam.from_state_dict(record["affine"]["checkpoint"]).parameters
    logits = {"constant": np.full_like(y, record["constant"]["logit"]),
              "affine": x @ theta[:2, None] + theta[2]}
    results = {}
    for name, values in logits.items():
        predictions = (values >= 0).astype(np.float64)
        errors = (predictions != y).ravel()
        count = int(errors.sum())
        results[name] = {"metrics": {"n": data.size, "mean_bce": float(learn.net.binary_losses(values, y).mean()),
                                     "error_count": count, "error_rate": count / data.size,
                                     "accuracy": (data.size - count) / data.size},
                         "logits": values.ravel().tolist(), "predictions": predictions.ravel().tolist(),
                         "errors": errors.tolist()}
    return results
