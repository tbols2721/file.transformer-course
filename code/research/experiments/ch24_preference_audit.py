"""A finite response policy isolates what a preference pair leaves unconstrained."""
import torch
from rt3_common import cli, module


def run(smoke=False):
    """Optimize the chapter's DPO loss with proxy versus truth-selected pairs."""
    m = module('16_post_training')
    answers = ['1 3 4', '1 1 1', '3 1 4']
    ref = torch.tensor([0.6,0.2,0.2], dtype=torch.float64).log()
    truth = torch.tensor([m.is_correct([4,1,3], a) for a in answers], dtype=torch.float64)
    proxy = torch.tensor([m.is_sorted_text(a) for a in answers], dtype=torch.float64)
    rows = []
    for label, winner in [('proxy_pair',1),('truth_pair',0)]:
        for beta in [0.2,1.0]:
            logits = ref.clone().requires_grad_()
            opt = torch.optim.SGD([logits], lr=0.1)
            for _ in range(2 if smoke else 100):
                logp = logits.log_softmax(0)
                loss, _ = m.dpo_loss(logp[winner],logp[2],ref[winner],ref[2],beta)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                logp = logits.log_softmax(0); p = logp.exp()
                loss, margin = m.dpo_loss(logp[winner],logp[2],ref[winner],ref[2],beta)
                rows.append(dict(arm=label,beta=beta,initial_true=0.6,
                    final_true=round(float(p@truth),6),proxy_pass=round(float(p@proxy),6),
                    dpo_loss=round(float(loss),6),margin=round(float(margin),6)))
    return rows


def main(argv=None):
    return cli(run, 24, ['code/16_post_training.py'], argv)

if __name__ == '__main__':
    main()
