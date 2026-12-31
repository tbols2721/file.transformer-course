"""sampling.py -- what maxTokens, temperature and topP do, in numbers you can check.

The three Converse parameters are the three knobs of the sampling loop you built
in Chapter 10.8 and Chapter 16.9 and in ``code/lab_gpt/my_gpt.py``:

* ``temperature`` divides the logits before the softmax;
* ``topP`` keeps the smallest set of most-likely tokens whose probability
  reaches p, then renormalises;
* ``maxTokens`` is the loop bound ``max_new_tokens``.

A hosted model's logits are not visible, so the examples use a small vector
of logits you choose. The arithmetic is the same.

Importing this module has no side effects (torch is imported only inside
``lab_gpt_top_p_support``).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """softmax(logits / temperature).  logits: (V,) -> probabilities: (V,)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive; 0 is handled as greedy by argmax()")
    z = np.asarray(logits, dtype=float) / temperature          # (V,)
    z = z - z.max()                                            # shift: same result, no overflow
    e = np.exp(z)                                              # (V,)
    return e / e.sum()                                         # (V,)


def entropy_bits(p) -> float:
    """Average surprise of a distribution, in bits (Chapter 16.5)."""
    p = np.asarray(p, dtype=float)
    kept = p[p > 0]
    return float(-(kept * np.log2(kept)).sum())


def top_p_filter(probs, top_p: float) -> np.ndarray:
    """Keep the most likely tokens until their mass reaches top_p; renormalise.

    The rule matches ``sample_next`` in code/lab_gpt/my_gpt.py: a token is
    dropped when the mass BEFORE it (of more likely tokens) already exceeds p.
    probs: (V,) -> (V,) with zeros for dropped tokens.
    """
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    probs = np.asarray(probs, dtype=float)                     # (V,)
    order = np.argsort(-probs, kind="stable")                  # most likely first
    mass_before = np.cumsum(probs[order]) - probs[order]       # (V,)
    keep = order[mass_before <= top_p]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def distribution(logits, temperature: float = 1.0, top_p: float = 1.0) -> np.ndarray:
    """The distribution a sampler draws from after both knobs are applied."""
    if temperature == 0:
        p = np.zeros(len(logits))
        p[int(np.argmax(logits))] = 1.0
        return p
    return top_p_filter(softmax(logits, temperature), top_p)


def sample_counts(logits, temperature: float, top_p: float, draws: int, seed: int) -> np.ndarray:
    """Draw ``draws`` tokens with a seeded generator; return how often each index came up."""
    rng = np.random.default_rng(seed)
    p = distribution(logits, temperature, top_p)
    picks = rng.choice(len(p), size=draws, p=p)
    return np.bincount(picks, minlength=len(p))


def lab_gpt_top_p_support(logits, temperature: float, top_p: float) -> list[int]:
    """Which token indices the repository's own sampler can return for these settings.

    Calls ``sample_next`` from code/lab_gpt/my_gpt.py many times with a fixed
    seed and returns the sorted set of indices it produced.
    """
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("my_gpt_for_bedrock", CODE / "lab_gpt" / "my_gpt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    row = torch.tensor([list(logits)], dtype=torch.float32)               # (1, V)
    picks = {int(module.sample_next(row, temperature=temperature, top_p=top_p)) for _ in range(2000)}
    return sorted(picks)


# ---------------------------------------------------------------- the budget
def context_budget(context_window: int, input_tokens: int, max_tokens: int) -> dict:
    """Does a request fit?  input + output must stay inside the context window.

    Returns the room left for output and whether ``max_tokens`` can be reached.
    The window size is a property of the model: read it from the model's card.
    """
    room = context_window - input_tokens
    return {"context_window": context_window, "input_tokens": input_tokens, "room_for_output": max(room, 0),
            "max_tokens": max_tokens, "fits": input_tokens < context_window,
            "max_tokens_reachable": max_tokens <= room}


def rough_token_estimate(text: str, chars_per_token: float = 4.0) -> int:
    """A planning estimate only: characters divided by an assumed ratio, rounded up.

    The real count depends on the model's tokenizer. Use the usage fields of a
    response, or the CountTokens operation, for a real number.
    """
    return math.ceil(len(text) / chars_per_token)


def history_growth(turns: int, system_tokens: int, user_tokens: int, answer_tokens: int) -> list[dict]:
    """Input tokens per call when a chat resends its whole history every turn.

    Call k sends: system + k user messages + (k - 1) earlier answers.
    """
    rows, total = [], 0
    for k in range(1, turns + 1):
        sent = system_tokens + k * user_tokens + (k - 1) * answer_tokens
        total += sent
        rows.append({"turn": k, "input_tokens": sent, "cumulative_input": total})
    return rows
