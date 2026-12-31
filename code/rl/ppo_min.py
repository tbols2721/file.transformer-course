"""Minimal actor-critic PPO for a finite, fixed-length categorical policy."""
from copy import deepcopy
import torch
from policy_gradient import distribution_stats


def gae(rewards, values, gamma=1.0, lam=0.95):
    """rewards (B,T), values (B,T+1), terminal value must be zero.
    Complete episodes only; for truncation, supply the bootstrap value instead.
    """
    advantage = torch.zeros_like(rewards)  # (B,T)
    tail = torch.zeros_like(rewards[:, 0])  # (B,)
    for t in reversed(range(rewards.shape[1])):
        delta = rewards[:, t] + gamma * values[:, t + 1] - values[:, t]  # (B,)
        tail = delta + gamma * lam * tail  # (B,)
        advantage[:, t] = tail
    return advantage.detach(), (advantage + values[:, :-1]).detach()  # (B,T) each


def clipped_surrogate(new_logp, old_logp, advantage, epsilon=0.2):
    ratio = (new_logp - old_logp.detach()).exp()  # (B,T)
    advantage = advantage.detach()  # (B,T)
    return torch.minimum(ratio * advantage,
                         ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)  # (B,T)


def train_ppo(policy, steps=120, batch=128, beta=0.2, lr=0.08, epochs=4, lam=0.95):
    """Tiny critic observes time and target-count prefix, not just time."""
    reference = deepcopy(policy).requires_grad_(False)
    T = policy.horizon
    critic = torch.nn.Parameter(torch.zeros(T, T + 1, device=policy.logits.device))  # (T,T+1)
    opt = torch.optim.Adam([policy.logits, critic], lr=lr)
    history = []
    for step in range(steps):
        with torch.no_grad():
            actions, old = policy.sample(batch)  # (B,T), (B,T)
            reward = (actions == 0).float().sum(-1)  # (B,)
            count = (actions == 0).long().cumsum(-1) - (actions == 0).long()  # (B,T)
            times = torch.arange(T, device=actions.device).expand_as(actions)  # (B,T)
            old_value = critic[times, count]  # (B,T)
            values = torch.cat([old_value, torch.zeros(batch, 1, device=actions.device)], -1)  # (B,T+1)
            rewards = torch.zeros_like(old)  # (B,T)
            rewards[:, -1] = reward
            advantage, target = gae(rewards, values, lam=lam)  # (B,T) each
        for _ in range(epochs):
            new = policy.logprobs(actions)  # (B,T)
            _, kl = distribution_stats(policy.logits, reference.logits)  # (T,), (T,)
            actor_loss = -clipped_surrogate(new, old, advantage).mean() + beta * kl.mean()
            value_loss = (critic[times, count] - target).square().mean()
            loss = actor_loss + 0.5 * value_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([policy.logits, critic], 1.0)
            opt.step()
        history.append(policy.metrics(reference))
    return history
