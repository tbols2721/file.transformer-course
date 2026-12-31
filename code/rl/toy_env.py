"""Reproducible Chapter 43 math probes, training, figures and best-of-n."""
import argparse
import json
import math
import platform
import time
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from policy_gradient import distribution_stats, reinforce_loss
from ppo_min import gae, train_ppo, clipped_surrogate
from grpo_min import train_grpo, group_normalize

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AUTHORING.md").is_file())
OUT = ROOT / "work/chapters/ch43"
FIG = ROOT / "tutorial/figures"


class TinyPolicy(torch.nn.Module):
    """A distribution per position, deliberately independent of the prefix."""
    def __init__(self, horizon=6, device="cpu"):
        super().__init__()
        self.horizon = horizon
        self.logits = torch.nn.Parameter(torch.zeros(horizon, 3, device=device))  # (T,V)

    def logprobs(self, actions):
        logp = self.logits.log_softmax(-1)  # (T,V)
        return logp.expand(actions.shape[0], -1, -1).gather(-1, actions[..., None]).squeeze(-1)  # (B,T)

    @torch.no_grad()
    def sample(self, batch):
        p = self.logits.softmax(-1)  # (T,V)
        actions = torch.multinomial(p, batch, replacement=True).T.contiguous()  # (B,T)
        return actions, self.logprobs(actions)  # (B,T) each

    @torch.no_grad()
    def metrics(self, reference):
        entropy, kl = distribution_stats(self.logits, reference.logits)  # (T,) each
        return dict(reward=float(self.logits.softmax(-1)[:, 0].sum()),
                    entropy=float(entropy.mean()), kl=float(kl.sum()), length=self.horizon)


def train_reinforce(policy, steps=120, batch=128, beta=0.0, lr=0.08):
    ref = deepcopy(policy).requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    hist = []
    baseline = 2.0  # independent of the current samples
    for step in range(steps):
        actions, _ = policy.sample(batch)  # (B,T)
        reward = (actions == 0).float().sum(-1)  # (B,)
        logp = policy.logprobs(actions)  # (B,T)
        _, kl = distribution_stats(policy.logits, ref.logits)  # (T,) each
        loss = reinforce_loss(logp, reward, baseline) + beta * kl.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        # Only previous batches influence the NEXT batch's baseline.
        baseline = 0.9 * baseline + 0.1 * float(reward.mean())
        hist.append(policy.metrics(ref))
    return hist


def probe(section):
    torch.manual_seed(0)
    torch.set_printoptions(precision=6, sci_mode=False)
    if section == 1:
        p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)  # (V,)
        reward = torch.tensor([2., 0., -1.], dtype=torch.float64)  # (V,)
        print("tokens=[a,b,c] p=", p.tolist(), "reward=", reward.tolist())
        print(f"J={float(p @ reward):.6f} trajectory=aba probability={float(p[0]*p[1]*p[0]):.6f} logp={float((p[[0,1,0]]).log().sum()):.6f}")
        trajectory = torch.tensor([0, 1, 0])  # (T,) aba
        gamma = 1.0
        terminal_reward = float((trajectory == 0).sum())
        returns = [gamma ** (len(trajectory) - 1 - t) * terminal_reward for t in range(len(trajectory))]
        print(f"gamma={gamma} terminal_reward={terminal_reward} returns={returns}")
    elif section == 2:
        z = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64).log().requires_grad_()  # (V,)
        r = torch.tensor([2., 0., -1.], dtype=torch.float64)  # (V,)
        p = z.softmax(-1)  # (V,)
        gradient = torch.autograd.grad(p @ r, z)[0]  # (V,)
        scores = torch.eye(3, dtype=torch.float64) - p.detach()  # (V,V)
        for b in [0., 0.8, float((p.detach()*r*scores.square().sum(-1)).sum()/(p.detach()*scores.square().sum(-1)).sum())]:
            samples = (r - b)[:, None] * scores  # (V,V)
            mean = (p.detach()[:, None] * samples).sum(0)  # (V,)
            variance = (p.detach()[:, None] * (samples - mean).square()).sum()
            print(f"baseline={b:.6f} mean={mean.tolist()} variance_trace={float(variance):.6f}")
        print("exact_autograd_gradient=", gradient.tolist())
        print("sample_a_gradient=", (2 * scores[0]).tolist())
        print("group_G=4 self_including_mean_gradient_factor=", 1-1/4)
    elif section == 3:
        policy = TinyPolicy()
        a, old = policy.sample(4)
        new = policy.logprobs(a)
        print("actions_shape=", tuple(a.shape), "old_requires_grad=", old.requires_grad, "new_requires_grad=", new.requires_grad)
        print("initial_metrics=", policy.metrics(deepcopy(policy)))
        print("sample_actions=", a.tolist(), "count_reward=", (a == 0).sum(-1).tolist())
    elif section == 4:
        value = 1 + 2/3
        qa, qb = 1 + 1 + 1/3, 1 + 1/3
        print(f"uniform_count prefix_count=1 remaining=2 V={value:.6f} Q_a={qa:.6f} Q_b={qb:.6f} A_a={qa-value:.6f} A_b={qb-value:.6f}")
        rewards = torch.tensor([[0., 0., 1.]])  # (B,T)
        values = torch.tensor([[0.4, 0.5, 0.6, 0.]])  # (B,T+1)
        deltas = rewards + values[:, 1:] - values[:, :-1]  # (B,T)
        print("rewards=", rewards.tolist(), "values=", values.tolist(), "deltas=", deltas.tolist())
        for lam in [0., 0.5, 0.95, 1.]:
            a, target = gae(rewards, values, lam=lam)
            print(f"lambda={lam:.2f} advantages={a.tolist()} targets={target.tolist()}")
        # Independent zero-mean reward noise, fixed +0.2 error in V at nonterminal states.
        noise = torch.randn(100000, 3, dtype=torch.float64)  # (B,T)
        approx_v = torch.tensor([0.2, 0.2, 0.2, 0.], dtype=torch.float64)  # (T+1,)
        for lam in [0., 0.5, 0.95, 1.]:
            a, _ = gae(noise, approx_v.expand(100000, -1), lam=lam)
            # Remove the initial baseline offset to isolate future-bootstrap return-target bias.
            bias = float(gae(torch.zeros(1,3,dtype=torch.float64), approx_v[None], lam=lam)[0][0,0] + 0.2)
            print(f"noise lambda={lam:.2f} bootstrap_bias={bias:.6f} variance={float(a[:,0].var(correction=0)):.6f}")
    elif section == 5:
        print(f"importance old_probability=0.200000 new_probability=0.300000 ratio={0.3/0.2:.6f}")
        for ratio in [0.6, 0.8, 1.0, 1.2, 1.5]:
            out = [float(clipped_surrogate(torch.tensor(math.log(ratio)), torch.tensor(0.), torch.tensor(a))) for a in [2., -2.]]
            print(f"ratio={ratio:.1f} A=+2 clipped={out[0]:.3f} A=-2 clipped={out[1]:.3f}")
        P = 7_000_000_000
        print(f"7B arithmetic: BF16_weights_GB={2*P/1e9:.1f} BF16_grad_GB={2*P/1e9:.1f} FP32_master_GB={4*P/1e9:.1f} Adam_two_FP32_GB={8*P/1e9:.1f}")
        print(f"four_BF16_models_GB={8*P/1e9:.1f} two_trainable_16byte_plus_two_frozen_2byte_GB={36*P/1e9:.1f} GRPO_one_trainable_plus_two_frozen_GB={20*P/1e9:.1f} RLVR_one_trainable_plus_ref_GB={18*P/1e9:.1f}")
    elif section == 6:
        rewards = torch.tensor([[1., 1., 0., 0.], [0., 0., 0., 0.]])  # (B,G)
        print("rewards=", rewards.tolist(), "advantages=", group_normalize(rewards).tolist())
        print("sample_std=", rewards.std(-1, correction=1).tolist())
        q = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)  # (V,)
        p = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)  # (V,)
        ratio = q / p  # (V,)
        k3 = ratio - ratio.log() - 1  # (V,)
        print(f"exact_KL={float((p*(p/q).log()).sum()):.6f} on_policy_k3_expectation={float(p@k3):.6f} old_reference_sample_k3_expectation={float(q@k3):.6f}")
    elif section == 7:
        q = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)  # (V,)
        r = torch.tensor([1., 0., 2., -1.], dtype=torch.float64)  # (V,)
        beta = 0.5
        u = q * (r/beta).exp(); p = u/u.sum()  # (V,) each
        J = p@r - beta*(p*(p/q).log()).sum()  # scalar
        print(f"Z={float(u.sum()):.6f} optimum={p.tolist()} J={float(J):.6f} beta_logZ={float(beta*u.sum().log()):.6f}")
        margin = 0.1 * ((-2.0 + 2.5) - (-5.0 + 4.0))
        print(f"DPO margin={margin:.6f} loss={float(-torch.nn.functional.logsigmoid(torch.tensor(margin,dtype=torch.float64))):.6f}")
        for n in [1, 4, 16]:
            print(f"p_success=0.25 n={n} oracle_best_of_n_success={1-(1-0.25)**n:.6f}")
    elif section == 8:
        for beta in [0.0, 0.1, 0.5, 2.0]:
            if beta:
                probs = torch.tensor([1/beta, 0., 0.], dtype=torch.float64).softmax(-1)  # (V,)
            else:
                probs = torch.tensor([1., 0., 0.], dtype=torch.float64)  # (V,)
            entropy = float(-torch.special.xlogy(probs, probs).sum())
            print(f"count_exact_optimum beta={beta:.1f} reward={float(6*probs[0]):.6f} entropy={entropy:.6f} seq_KL={6*(math.log(3)-entropy):.6f}")
        short_logp, long_logp, short_tokens, long_tokens = -2.0, -4.0, 2, 8
        print(f"length_demo short_logp={short_logp} short_tokens={short_tokens} long_logp={long_logp} long_tokens={long_tokens}")
        print(f"sum short={short_logp:.3f} long={long_logp:.3f} mean short={short_logp/short_tokens:.3f} long={long_logp/long_tokens:.3f}")
    elif section == 9:
        from grpo_min import grpo_loss
        new = torch.zeros(2, 4, requires_grad=True)  # (B,T)
        mask = torch.tensor([[1.,1.,0.,0.],[1.,1.,1.,0.]])  # (B,T)
        loss = grpo_loss(new, new.detach(), torch.tensor([1.,-1.]), mask, torch.zeros_like(new), 0.)
        loss.backward()
        print("mask=", mask.tolist(), "gradient=", new.grad.tolist())
        print("finite_gradient=", bool(torch.isfinite(new.grad).all()), "padding_gradient_zero=", bool((new.grad[mask == 0] == 0).all()))


def best_of_n():
    torch.manual_seed(9)
    policy = TinyPolicy()
    for n in [1, 4, 16]:
        a, _ = policy.sample(4096*n)  # (M*n,T)
        rewards = (a == 0).sum(-1).view(4096,n)  # (M,n)
        print(f"best_of_n={n} prompts=4096 samples={4096*n} mean_count={float(rewards.max(-1).values.float().mean()):.6f}")


def suite(device):
    start = time.monotonic()
    print(f"host={platform.node()} device={device} torch={torch.__version__}")
    if device == "cuda":
        print("gpu="+torch.cuda.get_device_name(0))
    histories = {}
    for beta in [0., 0.1, 0.2, 0.5, 2.]:
        torch.manual_seed(0)
        policy = TinyPolicy(device=device)
        key = f"reinforce_beta{beta}"
        initial = policy.metrics(deepcopy(policy))
        histories[key] = [initial] + train_reinforce(policy, beta=beta)
        print(key, json.dumps(histories[key][-1], sort_keys=True))
    for name, fn in [("ppo",train_ppo),("grpo",train_grpo)]:
        torch.manual_seed(0)
        policy = TinyPolicy(device=device)
        histories[name] = [policy.metrics(deepcopy(policy))] + fn(policy)
        print(name, json.dumps(histories[name][-1], sort_keys=True))
    if device == "cuda":
        torch.cuda.synchronize()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"toy_{device}.json").write_text(json.dumps(histories, indent=2))
    print(f"updates_per_run=120 PPO_GRPO_epochs=4 elapsed_seconds={time.monotonic()-start:.3f}")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist = json.loads((OUT/"toy_cuda.json").read_text())
    fig, axes = plt.subplots(1,3,figsize=(13,3.6))
    for k in ["reinforce_beta0.0","reinforce_beta0.2","reinforce_beta0.5","ppo","grpo"]:
        for ax, metric in zip(axes,["reward","entropy","kl"]):
            ax.plot([v[metric] for v in hist[k]],label=k)
            ax.set(xlabel="fresh rollout batch",ylabel=metric)
    axes[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(FIG/"ch43_training.png"); plt.close(fig)
    ratios = torch.linspace(0,2,201)  # (N,)
    fig, axes = plt.subplots(1,2,figsize=(9,3))
    for ax,a in zip(axes,[2.,-2.]):
        raw = ratios*a  # (N,)
        clipped = torch.minimum(raw,ratios.clamp(.8,1.2)*a)  # (N,)
        ax.plot(ratios,raw,"--",label="unclipped"); ax.plot(ratios,clipped,label="PPO")
        ax.set(xlabel="probability ratio",ylabel="surrogate",title=f"advantage {a:+g}")
        ax.axvline(.8,color="grey",alpha=.4); ax.axvline(1.2,color="grey",alpha=.4); ax.legend()
    fig.tight_layout(); fig.savefig(FIG/"ch43_ppo_clip.png"); plt.close(fig)
    print("figures=ch43_training.png,ch43_ppo_clip.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=int, choices=range(1,10))
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--best-of-n",action="store_true")
    parser.add_argument("--figures",action="store_true")
    parser.add_argument("--out",type=Path,help="write/read suite receipts and figures in this directory")
    args = parser.parse_args()
    if args.out is not None:
        OUT = FIG = args.out
        OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if args.probe: probe(args.probe)
    if args.suite: suite(args.device)
    if args.best_of_n: best_of_n()
    if args.figures: figures()
