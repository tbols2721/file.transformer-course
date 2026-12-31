"""sim_queue.py -- a small model of an at-least-once queue, for the lesson's experiment.

One message is delivered to a consumer. The consumer applies its side effect
and then, with probability ``p_crash``, dies before it deletes the message. A
message that is not deleted becomes visible again and is delivered again, up to
``max_receive`` deliveries; after that the queue moves it to the dead-letter
queue. The model has no clock: a delivery is one step.

Two consumers are compared. The naive one applies the side effect on every
delivery. The idempotent one records "done" together with the side effect and
skips a message that is already done.

Importing this module has no side effects.
"""
from __future__ import annotations

import random
import statistics


def deliver_one(p_crash: float, max_receive: int, idempotent: bool, rng: random.Random) -> dict:
    """Follow one message until it is deleted or dead-lettered."""
    effects, done, receives = 0, False, 0
    while receives < max_receive:
        receives += 1
        if not (idempotent and done):
            effects += 1                      # the side effect, for example "add one to a counter"
            done = True
        if rng.random() >= p_crash:           # the consumer survived and deleted the message
            return {"effects": effects, "receives": receives, "dead_lettered": False}
    return {"effects": effects, "receives": receives, "dead_lettered": True}


def run(p_crash: float, n_messages: int, max_receive: int, idempotent: bool, seed: int) -> dict:
    rng = random.Random(seed)
    results = [deliver_one(p_crash, max_receive, idempotent, rng) for _ in range(n_messages)]
    return {
        "duplicate_rate": sum(r["effects"] > 1 for r in results) / n_messages,
        "dlq_rate": sum(r["dead_lettered"] for r in results) / n_messages,
        "mean_receives": sum(r["receives"] for r in results) / n_messages,
    }


def experiment(p_values=(0.05, 0.2, 0.5), seeds=(0, 1, 2, 3, 4), n_messages: int = 2000, max_receive: int = 5) -> list[dict]:
    """One row per (p_crash, consumer): the mean and the range across seeds of the duplicate rate."""
    rows = []
    for p in p_values:
        for idempotent in (False, True):
            runs = [run(p, n_messages, max_receive, idempotent, seed) for seed in seeds]
            dup = [r["duplicate_rate"] for r in runs]
            rows.append({"p_crash": p, "consumer": "idempotent" if idempotent else "naive",
                         "dup_mean": statistics.mean(dup), "dup_min": min(dup), "dup_max": max(dup),
                         "dup_sd": statistics.stdev(dup),
                         "dlq_mean": statistics.mean(r["dlq_rate"] for r in runs),
                         "receives_mean": statistics.mean(r["mean_receives"] for r in runs),
                         "predicted_dup": 0.0 if idempotent else p, "predicted_dlq": p ** max_receive})
    return rows
