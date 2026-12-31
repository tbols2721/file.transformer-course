"""Group-relative PPO: same ratio, group advantages, no value network."""
from copy import deepcopy
import torch
from policy_gradient import distribution_stats
from ppo_min import clipped_surrogate


def group_normalize(rewards, eps=1e-6):
    """Match Ch24's sample-standard-deviation convention; reject G=1."""
    if rewards.shape[-1] < 2:
        raise ValueError("GRPO requires G > 1")
    mean = rewards.mean(-1, keepdim=True)  # (B,1)
    std = rewards.std(-1, keepdim=True, correction=1)  # (B,1)
    return ((rewards - mean) / (std + eps)).detach()  # (B,G)


def grpo_loss(new, old, advantage, mask, token_kl, beta=0.2):
    """new/old/mask/kl (N,T), advantage (N,); mean within each response."""
    terms = -clipped_surrogate(new, old, advantage[:, None]) + beta * token_kl  # (N,T)
    return ((terms * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def train_grpo(policy, steps=120, prompts=16, group=8, beta=0.2, lr=0.08, epochs=4):
    reference = deepcopy(policy).requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for step in range(steps):
        with torch.no_grad():
            actions, old = policy.sample(prompts * group)  # (B*G,T) each
            reward = (actions == 0).float().sum(-1).view(prompts, group)  # (B,G)
            advantage = group_normalize(reward).flatten()  # (B*G,)
        for _ in range(epochs):
            new = policy.logprobs(actions)  # (B*G,T)
            _, kl = distribution_stats(policy.logits, reference.logits)  # (T,) each
            loss = grpo_loss(new, old, advantage, torch.ones_like(new), kl.expand_as(new), beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        history.append(policy.metrics(reference))
    return history
