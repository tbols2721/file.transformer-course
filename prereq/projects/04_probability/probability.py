"""Exact finite probability on small authored models; no sampling or inference.

Public operations copy inputs and use Fraction arithmetic. See README.md for
the label, event, random-variable, and joint-law contracts.
"""

import argparse
from fractions import Fraction
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import platform
import sys


HERE = Path(__file__).resolve().parent


def rational(value):
    if type(value) not in (int, Fraction):
        raise ValueError("use int or Fraction values, not booleans, floats, or strings")
    return Fraction(value)


def _label(value):
    if type(value) in (str, int, Fraction):
        return
    if type(value) is tuple:
        for item in value:
            _label(item)
        return
    raise ValueError("outcomes must be strings, exact numbers, or tuples of those labels")


def validate_model(model):
    """Return a normalized Fraction copy; reject rather than renormalize weights."""
    if type(model) is not dict or not model:
        raise ValueError("a model must be a nonempty plain dictionary")
    result = {}
    for outcome, weight in model.items():
        _label(outcome)
        weight = rational(weight)
        if weight < 0:
            raise ValueError("probability weights cannot be negative")
        result[outcome] = weight
    if sum(result.values(), Fraction(0)) != 1:
        raise ValueError("probability weights must sum to exactly one")
    return result


def _event(model, event):
    if type(event) not in (set, frozenset, list, tuple):
        raise ValueError("an event must be a set, frozenset, list, or tuple of outcomes")
    members = set()
    for outcome in event:
        _label(outcome)
        if outcome not in model:
            raise ValueError("event contains an unknown outcome")
        members.add(outcome)
    return members


def _probability(model, members):
    return sum((model[outcome] for outcome in members), Fraction(0))


def probability(model, event):
    model = validate_model(model)
    return _probability(model, _event(model, event))


def conditional_probability(model, event, given):
    model = validate_model(model)
    event, given = _event(model, event), _event(model, given)
    denominator = _probability(model, given)
    if denominator == 0:
        raise ValueError("conditioning requires positive probability")
    return _probability(model, event & given) / denominator


def condition(model, given):
    """Restrict to the given event and renormalize; retain its zero-weight members."""
    model = validate_model(model)
    members = _event(model, given)
    denominator = _probability(model, members)
    if denominator == 0:
        raise ValueError("conditioning requires positive probability")
    return {outcome: weight/denominator for outcome, weight in model.items() if outcome in members}


def _variable(model, variable):
    if type(variable) is not dict:
        raise ValueError("a random variable must be a plain dictionary")
    for outcome in variable:
        _label(outcome)
    if set(variable) != set(model):
        raise ValueError("random variable must cover exactly the model outcomes")
    return {outcome: rational(variable[outcome]) for outcome in model}


def _variables(model, variables, minimum=1):
    if type(variables) not in (list, tuple) or len(variables) < minimum:
        raise ValueError(f"provide a list or tuple of at least {minimum} random variables")
    return [_variable(model, variable) for variable in variables]


def pushforward(model, variable):
    model = validate_model(model)
    variable = _variable(model, variable)
    law = {}
    for outcome, weight in model.items():
        value = variable[outcome]
        law[value] = law.get(value, Fraction(0)) + weight
    return law


def joint_law(model, variables):
    """The result has tuple-valued keys, even for a single supplied variable."""
    model = validate_model(model)
    variables = _variables(model, variables)
    law = {}
    for outcome, weight in model.items():
        values = tuple(variable[outcome] for variable in variables)
        law[values] = law.get(values, Fraction(0)) + weight
    return law


def marginal(law, axis):
    """Project one coordinate of a nonempty, equal-arity numeric joint law."""
    law = validate_model(law)
    first = next(iter(law))
    if type(first) is not tuple or not first:
        raise ValueError("a joint law requires nonempty tuple outcomes")
    width = len(first)
    if type(axis) is not int or not 0 <= axis < width:
        raise ValueError("axis must be an in-range integer, not a boolean")
    result = {}
    for values, weight in law.items():
        if type(values) is not tuple or len(values) != width:
            raise ValueError("joint outcomes must have equal tuple lengths")
        values = tuple(rational(value) for value in values)
        key = values[axis]
        result[key] = result.get(key, Fraction(0)) + weight
    return result


def expectation(model, variable):
    model = validate_model(model)
    variable = _variable(model, variable)
    return sum((weight*variable[outcome] for outcome, weight in model.items()), Fraction(0))


def variance(model, variable):
    model = validate_model(model)
    variable = _variable(model, variable)
    mean = expectation(model, variable)
    return sum((weight*(variable[outcome]-mean)**2 for outcome, weight in model.items()), Fraction(0))


def covariance(model, left, right):
    model = validate_model(model)
    left, right = _variable(model, left), _variable(model, right)
    mean_left, mean_right = expectation(model, left), expectation(model, right)
    return sum((weight*(left[outcome]-mean_left)*(right[outcome]-mean_right)
                for outcome, weight in model.items()), Fraction(0))


def events_independent(model, left, right):
    """Check a pair of events; disjointness alone does not imply independence."""
    model = validate_model(model)
    left, right = _event(model, left), _event(model, right)
    return _probability(model, left & right) == _probability(model, left)*_probability(model, right)


def independent(model, variables):
    """Mutual independence: check every Cartesian cell, including missing cells."""
    model = validate_model(model)
    variables = _variables(model, variables, minimum=2)
    joint = joint_law(model, variables)
    marginals = [marginal(joint, axis) for axis in range(len(variables))]
    for values in product(*(sorted(law) for law in marginals)):
        expected = Fraction(1)
        for law, value in zip(marginals, values):
            expected *= law[value]
        if joint.get(values, Fraction(0)) != expected:
            return False
    return True


def pairwise_independent(model, variables):
    model = validate_model(model)
    variables = _variables(model, variables, minimum=2)
    return all(independent(model, pair) for pair in combinations(variables, 2))


def sample_summary(values):
    """Describe a finite record; m-1 is a defined divisor, not an inferred guarantee."""
    if type(values) not in (list, tuple) or len(values) < 2:
        raise ValueError("sample summary requires at least two exact observations")
    values = [rational(value) for value in values]
    count = len(values)
    mean = sum(values, Fraction(0))/count
    centered_sum = sum(((value-mean)**2 for value in values), Fraction(0))
    return {"count": count, "mean": mean, "centered_sum": centered_sum,
            "empirical_variance": centered_sum/count, "sample_variance": centered_sum/(count-1)}


def encode_outcome(outcome):
    """Typed encodings distinguish numeric 1 from the label '1' and tuples."""
    _label(outcome)
    if type(outcome) is str:
        return {"type": "label", "value": outcome}
    if type(outcome) is tuple:
        return {"type": "tuple", "items": [encode_outcome(value) for value in outcome]}
    return {"type": "rational", "value": str(rational(outcome))}


def law_records(model):
    return [{"outcome": encode_outcome(outcome), "probability": str(weight)}
            for outcome, weight in validate_model(model).items()]


def jsonable(value):
    if type(value) is Fraction:
        return str(value)
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise ValueError("JSON object names must be strings; use law_records for laws")
        return {key: jsonable(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return [jsonable(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError("unsupported result type; exact rational values must remain exact")


def _equal(actual, expected):
    return {"actual": actual, "expected": expected, "passed": actual == expected}


def experiment():
    checks = {}
    prior, sensitivity, false_alarm = Fraction(1, 100), Fraction(9, 10), Fraction(1, 20)
    inspection = {("defect", "alarm"): prior*sensitivity,
                  ("defect", "quiet"): prior*(1-sensitivity),
                  ("sound", "alarm"): (1-prior)*false_alarm,
                  ("sound", "quiet"): (1-prior)*(1-false_alarm)}
    defect = {outcome for outcome in inspection if outcome[0] == "defect"}
    sound = set(inspection)-defect
    alarm = {outcome for outcome in inspection if outcome[1] == "alarm"}
    alarm_probability = probability(inspection, alarm)
    posterior = conditional_probability(inspection, defect, alarm)
    total_probability = (conditional_probability(inspection, alarm, defect)*probability(inspection, defect)
                         + conditional_probability(inspection, alarm, sound)*probability(inspection, sound))
    checks["inspection_joint_weights"] = _equal(list(inspection.values()),
                                                [Fraction(9, 1000), Fraction(1, 1000), Fraction(99, 2000), Fraction(1881, 2000)])
    checks["alarm_probability"] = _equal(alarm_probability, Fraction(117, 2000))
    checks["total_probability"] = _equal(total_probability, Fraction(117, 2000))
    checks["inspection_posterior"] = _equal(posterior, Fraction(2, 13))
    checks["sensitivity"] = _equal(conditional_probability(inspection, alarm, defect), Fraction(9, 10))
    checks["false_alarm"] = _equal(conditional_probability(inspection, alarm, sound), Fraction(1, 20))

    dice = {(first, second): Fraction(1, 36) for first in range(1, 7) for second in range(1, 7)}
    first, second = ({outcome: outcome[axis] for outcome in dice} for axis in (0, 1))
    total = {outcome: sum(outcome) for outcome in dice}
    sum_law = pushforward(dice, total)
    joint_dice = joint_law(dice, [first, second])
    counts = [36*sum_law[value] for value in range(2, 13)]
    high_sum = {outcome for outcome in dice if total[outcome] >= 10}
    one_six = {outcome for outcome in dice if 6 in outcome}
    dice_probabilities = {"sum_seven": probability(dice, [outcome for outcome in dice if total[outcome] == 7]),
                         "sum_at_least_ten": probability(dice, high_sum),
                         "at_least_one_six": probability(dice, one_six),
                         "both": probability(dice, high_sum & one_six),
                         "either": probability(dice, high_sum | one_six)}
    checks["dice_sum_counts"] = _equal(counts, [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1])
    checks["dice_sum_mean"] = _equal(expectation(dice, total), Fraction(7))
    checks["dice_sum_variance"] = _equal(variance(dice, total), Fraction(35, 6))
    checks["dice_covariance"] = _equal(covariance(dice, first, second), Fraction(0))
    checks["dice_independence"] = _equal(independent(dice, [first, second]), True)
    for axis in (0, 1):
        law = marginal(joint_dice, axis)
        checks[f"dice_marginal_{axis}"] = _equal([law[value] for value in range(1, 7)], [Fraction(1, 6)]*6)
    for name, expected in zip(dice_probabilities, [Fraction(1, 6), Fraction(1, 6), Fraction(11, 36), Fraction(5, 36), Fraction(1, 3)]):
        checks[f"dice_{name}"] = _equal(dice_probabilities[name], expected)

    bits = {outcome: Fraction(1, 4) for outcome in ((0, 0), (0, 1), (1, 0), (1, 1))}
    x = {outcome: outcome[0] for outcome in bits}
    y = {outcome: outcome[1] for outcome in bits}
    z = {outcome: outcome[0] ^ outcome[1] for outcome in bits}
    bit_variables = [x, y, z]
    bit_joint = joint_law(bits, bit_variables)
    pairwise = pairwise_independent(bits, bit_variables)
    mutual = independent(bits, bit_variables)
    for index, variable in enumerate(bit_variables):
        checks[f"bit_{index}_mean"] = _equal(expectation(bits, variable), Fraction(1, 2))
        checks[f"bit_{index}_variance"] = _equal(variance(bits, variable), Fraction(1, 4))
    checks["xor_pairwise_independence"] = _equal(pairwise, True)
    checks["xor_mutual_independence"] = _equal(mutual, False)

    square_model = {value: Fraction(1, 3) for value in (-1, 0, 1)}
    square_x = {value: value for value in square_model}
    square_y = {value: value*value for value in square_model}
    square_joint = joint_law(square_model, [square_x, square_y])
    square_values = {"mean_x": expectation(square_model, square_x), "mean_y": expectation(square_model, square_y),
                     "variance_x": variance(square_model, square_x), "variance_y": variance(square_model, square_y),
                     "covariance": covariance(square_model, square_x, square_y),
                     "independent": independent(square_model, [square_x, square_y])}
    for name, expected in zip(square_values, [Fraction(0), Fraction(2, 3), Fraction(2, 3), Fraction(2, 9), Fraction(0), False]):
        checks[f"square_{name}"] = _equal(square_values[name], expected)

    sample = sample_summary([1, 2, 4])
    for name, expected in zip(sample, [3, Fraction(7, 3), Fraction(14, 3), Fraction(14, 9), Fraction(7, 3)]):
        checks[f"sample_{name}"] = _equal(sample[name], expected)
    triple_cell = bit_joint.get((1, 1, 1), Fraction(0))
    triple_product = expectation(bits, x)*expectation(bits, y)*expectation(bits, z)
    square_cell = square_joint[(0, 0)]
    square_product = marginal(square_joint, 0)[0]*marginal(square_joint, 1)[0]
    controls = {
        "pairwise_implies_mutual": {"pairwise": pairwise, "mutual": mutual, "cell": [1, 1, 1],
                                    "actual_mass": triple_cell, "factorized_mass": triple_product,
                                    "rejected": pairwise and not mutual and triple_cell == 0 and triple_product == Fraction(1, 8)},
        "zero_covariance_implies_independence": {"covariance": square_values["covariance"],
                                                "cell": [0, 0], "actual_mass": square_cell,
                                                "factorized_mass": square_product,
                                                "rejected": square_values["covariance"] == 0 and not square_values["independent"]
                                                and square_cell == Fraction(1, 3) and square_product == Fraction(1, 9)},
        "divide_by_m_for_sample_variance": {"wrong_for_this_definition": sample["empirical_variance"],
                                           "required": sample["sample_variance"],
                                           "rejected": sample["empirical_variance"] == Fraction(14, 9)
                                           and sample["sample_variance"] == Fraction(7, 3)
                                           and sample["empirical_variance"] != sample["sample_variance"]},
    }
    result = {"schema_version": 1, "arithmetic": "exact Fraction; no tolerances or random sampling",
              "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                          "system": platform.system(), "machine": platform.machine()},
              "source_sha256": {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                                for name in ("probability.py", "test_probability.py", "PROTOCOL.md")},
              "inspection": {"prior": prior, "sensitivity": sensitivity, "false_alarm": false_alarm,
                             "model": law_records(inspection), "alarm_probability": alarm_probability,
                             "total_probability": total_probability, "posterior": posterior,
                             "conditional_alarm_model": law_records(condition(inspection, alarm))},
              "dice": {"model": law_records(dice), "joint": law_records(joint_dice),
                       "marginals": [law_records(marginal(joint_dice, axis)) for axis in (0, 1)],
                       "sum_law": law_records(sum_law), "sum_counts": counts,
                       "sum_mean": expectation(dice, total), "sum_variance": variance(dice, total),
                       "probabilities": dice_probabilities},
              "xor": {"model": law_records(bits), "joint": law_records(bit_joint),
                      "variables": [{"bits": list(outcome), "values": [variable[outcome] for variable in bit_variables]}
                                    for outcome in bits], "pairwise_independent": pairwise, "mutually_independent": mutual},
              "square": {"model": law_records(square_model), "joint": law_records(square_joint), **square_values},
              "sample": {"values": [1, 2, 4], **sample}, "checks": checks, "negative_controls": controls,
              "passed": all(check["passed"] for check in checks.values()) and all(control["rejected"] for control in controls.values())}
    return jsonable(result)


def check_saved(result, saved):
    if not result["passed"]:
        raise ValueError("one or more exact experiment gates failed")
    if type(saved) is not dict:
        raise ValueError("saved evidence must be a JSON object")
    for field in ("runtime", "source_sha256"):
        if result[field] != saved.get(field):
            raise ValueError(f"saved {field} differs; inspect provenance before replacing evidence")
    if result != saved:
        raise ValueError("saved result differs despite matching runtime and source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with adjacent saved results.json")
    args = parser.parse_args()
    result = experiment()
    if args.check:
        try:
            check_saved(result, json.loads((HERE/"results.json").read_text()))
        except (OSError, ValueError) as error:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        print("PASS: exact probability experiment and saved evidence match")
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
