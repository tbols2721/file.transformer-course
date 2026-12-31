"""Score-function losses; all functions also work on CPU."""
import torch


def reinforce_loss(logp, returns, baseline=0.0):
    """logp (B,T), returns/baseline (B,): sequence-summed REINFORCE."""
    advantage = (returns - baseline).detach()  # (B,) no reward gradient
    return -(logp.sum(-1) * advantage).mean()  # scalar


def distribution_stats(logits, reference_logits):
    """Exact entropy and KL(p‖q) of each categorical row."""
    logp = logits.log_softmax(-1)  # (...,V)
    logq = reference_logits.detach().log_softmax(-1)  # (...,V)
    p = logp.exp()  # (...,V)
    return -(p * logp).sum(-1), (p * (logp - logq)).sum(-1)  # (...,), (...,)


def leave_one_out(rewards):
    """Independent baseline for each response in an IID group, G > 1."""
    if rewards.shape[-1] < 2:
        raise ValueError("leave-one-out requires G > 1")
    baseline = (rewards.sum(-1, keepdim=True) - rewards) / (rewards.shape[-1] - 1)  # (B,G)
    return (rewards - baseline).detach()  # (B,G)
