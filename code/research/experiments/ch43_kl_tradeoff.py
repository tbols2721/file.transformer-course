"""Multi-seed KL sweep using Chapter 43's actual REINFORCE trainer."""
from rt6_common import chapter, cli
import torch


def experiment(out, smoke, device):
    """Change beta; measure exact learned-policy reward, entropy and response KL."""
    env = chapter('rl', 'toy_env')
    steps = 3 if smoke else 120
    rows = []
    for seed in ([0] if smoke else [0, 1, 2]):
        for beta in (0., .5, 2.):
            torch.manual_seed(seed)
            policy = env.TinyPolicy(device='cpu')
            history = env.train_reinforce(policy, steps=steps, beta=beta)
            rows.append(dict(seed=seed, beta=beta, history=history, **history[-1]))
    return dict(steps=steps, rows=rows)


def summarize(r):
    return 'seed beta exact_reward entropy_nats_per_token KL_nats_per_response\n' + '\n'.join(
        f"{v['seed']} {v['beta']:.1f} {v['reward']:.6f} {v['entropy']:.6f} {v['kl']:.6f}" for v in r['rows'])


def main(argv=None):
    return cli(43, experiment, summarize, argv)


if __name__ == '__main__':
    main()
