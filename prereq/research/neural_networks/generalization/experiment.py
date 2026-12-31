"""Fixed train/validation/test protocol and deliberately wrong controls."""

import copy
import hashlib
import json
import math

import numpy as np

import baselines
import learning as learn


RATES = (.003, .01, .03)
FIXTURE = np.array([[-1, -.5], [-.75, .25], [-.25, .75], [.25, -1], [.5, .5],
                    [.75, -.25], [1, 1]], dtype=np.float64)


def fixture():
    x = FIXTURE.copy()
    return x, ((x[:, :1] * x[:, 1:]) > 0).astype(np.float64)


def compare(name, observed, expected, atol=1e-12, rtol=1e-10):
    a, b = np.asarray(observed, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("comparison requires matching nonempty finite arrays")
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("comparison tolerances must be finite and nonnegative")
    error = np.abs(a - b).ravel()
    allowance = (atol + rtol * np.maximum(np.abs(a), np.abs(b))).ravel()
    if not np.isfinite(error).all() or not np.isfinite(allowance).all():
        raise ValueError("comparison arithmetic must be finite")
    worst = int(np.argmax(error - allowance))
    return {"name": name, "coordinates": a.size, "atol": atol, "rtol": rtol,
            "max_absolute_error": float(error.max()), "worst_flat_index": worst,
            "worst_error": float(error[worst]), "worst_allowance": float(allowance[worst]),
            "passed": bool(np.all(error <= allowance))}


def fixture_audits():
    x, y = fixture()
    theta = learn.initial_parameters()
    full = learn.loss_gradient(theta, x, y)
    manual = learn.manual_loss_gradient(theta, x, y)
    batches = [learn.loss_gradient(theta, x[a:b], y[a:b]) for a, b in ((0, 3), (3, 6), (6, 7))]
    sizes = (3, 3, 1)
    numerical = []
    for key in ("loss", "gradient"):
        numerical.append(compare("fixture_tape_manual_" + key, full[key], manual[key]))
        weighted = sum(size * batch[key] for size, batch in zip(sizes, batches)) / len(x)
        numerical.append(compare("fixture_weighted_batches_" + key, weighted, full[key]))
    theta_affine = np.array([.25, -.5, .125], dtype=np.float64)
    analytic = baselines.affine_loss_gradient(theta_affine, x, y)["gradient"]
    finite = []
    for coordinate in range(3):
        plus, minus = theta_affine.copy(), theta_affine.copy()
        plus[coordinate] += 1e-5
        minus[coordinate] -= 1e-5
        finite.append((baselines.affine_loss_gradient(plus, x, y)["loss"]
                       - baselines.affine_loss_gradient(minus, x, y)["loss"]) / 2e-5)
    numerical.append(compare("affine_centered_difference", analytic, finite, 1e-9, 1e-7))
    return numerical


def run_to_end(trainer):
    rows = []
    while not trainer.done:
        rows.append(trainer.step())
    return rows


def rejected(action):
    try:
        action()
    except ValueError:
        return True
    return False


def defect_controls():
    """Small independent fixtures; no access to the principal test factory."""
    x, y = fixture()
    train, validation, test = (learn.Dataset(role, x, y) for role in ("train", "validation", "test"))
    trainer = learn.Trainer(train, .01, epochs=2, batch_size=3)
    first = trainer.step()
    checkpoint = trainer.state_dict()
    suffix = run_to_end(trainer)
    candidates = [{"name": "fixture", "checkpoint": trainer.state_dict()}]
    chosen = learn.select_candidate(train, validation, candidates)
    factory_calls = []

    def factory():
        factory_calls.append("called")
        return test

    gate = learn.TestEvaluator(factory)
    controls = [{"name": "validation_cannot_train", "detected": rejected(lambda: learn.Trainer(validation, .01))},
                {"name": "test_cannot_select", "detected": rejected(lambda: learn.select_candidate(train, test, candidates))}]
    before = rejected(lambda: gate.evaluate(candidates[0]))
    controls.append({"name": "unsealed_test_access", "detected": before and len(factory_calls) == 0,
                     "factory_calls_after_rejection": len(factory_calls)})
    gate.evaluate(chosen)
    repeated = rejected(lambda: gate.evaluate(chosen))
    controls.append({"name": "second_test_access", "detected": repeated and len(factory_calls) == 1,
                     "factory_calls_after_rejection": len(factory_calls)})
    theta = learn.initial_parameters()
    full = learn.loss_gradient(theta, x, y)
    batches = [learn.loss_gradient(theta, x[a:b], y[a:b]) for a, b in ((0, 3), (3, 6), (6, 7))]
    comparisons = [compare("wrong_unweighted_" + key, sum(row[key] for row in batches) / 3, full[key])
                   for key in ("loss", "gradient")]
    controls.append({"name": "unweighted_batch_means", "detected": all(not row["passed"] for row in comparisons),
                     "comparisons": comparisons})
    dropped = copy.deepcopy([first] + suffix)
    dropped[2]["indices"] = []
    controls.append({"name": "dropped_last_row", "detected": rejected(lambda: learn.audit_coverage(dropped, 7, 3, 2))})
    reset = copy.deepcopy(checkpoint)
    reset["optimizer"] = learn.adam.Adam(np.array(reset["optimizer"]["theta"], dtype=np.float64), alpha=.01).state_dict()
    controls.append({"name": "reset_adam_state", "detected": rejected(lambda: learn.Trainer.from_state_dict(reset, train))})
    wrong_rng = copy.deepcopy(checkpoint)
    wrong_rng["sampler"]["rng_state"] = learn.EpochSampler(7, 3, 0).state_dict()["rng_state"]
    wrong_rows = run_to_end(learn.Trainer.from_state_dict(wrong_rng, train))
    differing = [i for i, (a, b) in enumerate(zip(suffix, wrong_rows)) if a["indices"] != b["indices"]]
    controls.append({"name": "reset_shuffle_rng", "detected": bool(differing),
                     "first_changed_suffix_index": differing[0] if differing else None})
    return controls


def partition_audit(train, validation, test):
    records = [train.record(), validation.record(), test.record()]
    pairs = []
    for left, right in ((0, 1), (0, 2), (1, 2)):
        a, b = records[left], records[right]
        ids_a, ids_b = set(a["row_ids"]), set(b["row_ids"])
        values_a, values_b = set(map(tuple, a["x"])), set(map(tuple, b["x"]))
        pairs.append({"partitions": [a["role"], b["role"]], "shared_draw_ids": len(ids_a & ids_b),
                      "shared_coordinate_pairs": len(values_a & values_b)})
    return {"pairs": pairs, "draw_ids_disjoint": all(row["shared_draw_ids"] == 0 for row in pairs),
            "interpretation": "iid draws have distinct identities; equal coordinate values are permitted"}


def run():
    numerical = fixture_audits()
    controls = defect_controls()
    train, validation = learn.generate("train", 257, 1101), learn.generate("validation", 257, 2202)
    trained, candidates = [], []
    for alpha in RATES:
        trainer = learn.Trainer(train, alpha)
        prefix = [trainer.step() for _ in range(137)]
        checkpoint = trainer.state_dict()
        suffix = run_to_end(trainer)
        # JSON round-trip is intentional: no live optimizer or RNG object survives.
        resumed = learn.Trainer.from_state_dict(json.loads(learn.canonical(checkpoint)), train)
        resumed_suffix = run_to_end(resumed)
        rows = prefix + suffix
        state = trainer.state_dict()
        name = "dense_alpha_" + str(alpha)
        tape = learn.loss_gradient(trainer.parameters, *train.arrays("train"))
        manual = learn.manual_loss_gradient(trainer.parameters, *train.arrays("train"))
        numerical.extend(compare(name + "_final_" + key, tape[key], manual[key]) for key in ("loss", "gradient"))
        trained.append({"name": name, "alpha": alpha, "trace": rows, "checkpoint_at_137": checkpoint,
                        "final_checkpoint": state, "initial_parameters": learn.initial_parameters().tolist(),
                        "initial_train_metrics": learn.evaluate(learn.initial_parameters(), train, "train")["metrics"],
                        "final_train": learn.evaluate(trainer.parameters, train, "train"),
                        "coverage_passed": learn.audit_coverage(rows, 257, 32, 60),
                        "updates": len(rows), "epochs": sum(row["epoch_end"] is not None for row in rows),
                        "resume": {"suffix_updates": len(suffix), "suffix_equal": suffix == resumed_suffix,
                                   "final_state_equal": state == resumed.state_dict(),
                                   "suffix_sha256": learn.digest(suffix), "resumed_suffix_sha256": learn.digest(resumed_suffix)}})
        candidates.append({"name": name, "checkpoint": state})
    frozen_baselines = baselines.fit(train)
    baseline_sha = hashlib.sha256(frozen_baselines).hexdigest()
    selected = learn.select_candidate(train, validation, candidates)
    trace = ["all_candidate_training_completed", "baselines_frozen", "validation_selection_sealed"]

    def delayed_test():
        # This assertion runs at the boundary; it is more than a report string.
        if (trace[-1] != "validation_selection_sealed" or not selected.sha256
                or hashlib.sha256(frozen_baselines).hexdigest() != baseline_sha):
            raise ValueError("test creation occurred before selection")
        trace.append("principal_test_generated")
        return learn.generate("test", 738, 3303)

    evaluator = learn.TestEvaluator(delayed_test)
    tested = evaluator.evaluate(selected)
    test = learn.Dataset("test", np.array(tested["dataset"]["x"], dtype=np.float64),
                         np.array(tested["dataset"]["y"], dtype=np.float64))
    baseline_test = baselines.score(frozen_baselines, test, "test")
    trace.append("frozen_selected_and_baselines_scored")
    partitions = partition_audit(train, validation, test)
    baseline_record = json.loads(frozen_baselines)
    baseline_record.update({"frozen_sha256": baseline_sha, "unchanged": hashlib.sha256(frozen_baselines).hexdigest() == baseline_sha,
                            "train": baselines.score(frozen_baselines, train, "train"), "test": baseline_test})
    gates = {"numerical_count": len(numerical) == 11, "numerical": all(row["passed"] for row in numerical),
             "control_count": len(controls) == 8, "controls": all(row["detected"] for row in controls),
             "training_budget": all(row["updates"] == 540 and row["epochs"] == 60 for row in trained),
             "training_coverage": all(row["coverage_passed"] for row in trained),
             "resume": all(row["resume"]["suffix_equal"] and row["resume"]["final_state_equal"] for row in trained),
             "matched_dense_batches": all([r["indices"] for r in row["trace"]] == [r["indices"] for r in trained[0]["trace"]] for row in trained),
             "matched_baseline_batches": [r["indices"] for r in baseline_record["affine"]["trace"]]
                 == [r["indices"] for r in trained[0]["trace"]],
             "affine_budget": len(baseline_record["affine"]["trace"]) == 540,
             "affine_coverage": learn.audit_coverage(baseline_record["affine"]["trace"], 257, 32, 60),
             "baselines_unchanged": baseline_record["unchanged"], "disjoint_draws": partitions["draw_ids_disjoint"],
             "test_access": evaluator.factory_calls == 1 and tested["selection_sha256"] == selected.sha256,
             "deterministic_selection": selected.record()["winner_index"] == min(
                 range(len(RATES)), key=lambda i: selected.record()["candidates"][i]["validation"]["mean_bce"])}
    return {"data": {"train": train.record(), "validation": validation.record(), "partitions": partitions},
            "seed_plan": {"train": 1101, "validation": 2202, "test": 3303, "initialization": 4301, "shuffle": 5401},
            "numerical": numerical, "controls": controls, "training": trained, "baselines": baseline_record,
            "selection": selected.record(), "selection_sha256": selected.sha256, "test": tested,
            "workflow_trace": trace, "gates": gates, "passed": all(gates.values())}
