"""Train a tiny XOR network with full-batch gradient descent and JSON records."""

import argparse
import json
from pathlib import Path

from network import Network, XOR, checkpoint, finite_number, gradient_check, restore, sigmoid


def experiment(seed=0, hidden=4, steps=4000, learning_rate=0.5, record=None):
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if record is None:
        network = Network.initialize(hidden=hidden, seed=seed)
        previous_steps = 0
    else:
        network = restore(record)
        previous_steps = record["completed_steps"]
        learning_rate = record["learning_rate"]
        seed = record["seed"]
    if not finite_number(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    initial_loss = network.loss_and_gradients(XOR)[0]
    error, _ = gradient_check(network, XOR)
    trajectory = [{"step": previous_steps, "loss": initial_loss}]
    for index in range(steps):
        network.step(XOR, learning_rate)
        if (index + 1) % 500 == 0 or index + 1 == steps:
            trajectory.append({"step": previous_steps + index + 1,
                               "loss": network.loss_and_gradients(XOR)[0]})
    predictions = [sigmoid(network.forward(x)[1]) for x, _ in XOR]
    report = {
        "task": "XOR mechanism demonstration; all four inputs are training data",
        "seed": seed, "hidden_width": network.hidden,
        "parameters": len(network.parameters), "learning_rate": learning_rate,
        "starting_step": previous_steps, "completed_steps": previous_steps + steps,
        "starting_loss": initial_loss, "final_loss": network.loss_and_gradients(XOR)[0],
        "max_gradient_absolute_error_at_start": error,
        "probabilities_in_00_01_10_11_order": predictions,
        "correct_training_cases": sum(int(p >= 0.5) == int(y)
                                      for p, (_, y) in zip(predictions, XOR)),
        "trajectory": trajectory,
        "generalization_claim": "none; no held-out data in this finite truth-table demonstration",
    }
    return report, checkpoint(network, previous_steps + steps, learning_rate, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    try:
        record = json.loads(args.resume.read_text()) if args.resume else None
        if args.resume is not None and not isinstance(record, dict):
            raise ValueError("checkpoint must be an object")
        report, saved = experiment(args.seed, args.hidden, args.steps, args.learning_rate, record)
        if args.save:
            args.save.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
