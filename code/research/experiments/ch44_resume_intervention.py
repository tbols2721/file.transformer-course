"""Controlled resume diagnostic: optimizer ownership versus restored moments."""
from rt6_common import chapter, cli
import copy
import torch


def experiment(out, smoke, device):
    """Compare the next update with uninterrupted training, using a frozen batch."""
    gallery = chapter('debug', 'bug_gallery')
    model = gallery.build('cpu', tiny=smoke)
    x, y = gallery.batch('cpu', B=2, T=16)  # (B,T) each
    opt = gallery.make_optimizer(model, .003, 0.)
    steps = 2 if smoke else 12
    def update(m, o):
        m.zero_grad(set_to_none=True)
        o.zero_grad(set_to_none=True)
        loss = gallery.loss_fn(m, x, y)
        loss.backward()
        o.step()
    for _ in range(steps):
        update(model, opt)
    checkpoint = copy.deepcopy(dict(model=model.state_dict(), optimizer=opt.state_dict()))
    torch.save(checkpoint, out/'checkpoint.pt')
    update(model, opt)
    rows = []
    for arm in ['stale_owner', 'fresh_moments', 'restored']:
        restored = gallery.build('cpu', tiny=smoke)
        restored.load_state_dict(checkpoint['model'])
        owner = gallery.build('cpu', tiny=smoke) if arm == 'stale_owner' else restored
        optimizer = gallery.make_optimizer(owner, .003, 0.)
        if arm != 'fresh_moments':
            optimizer.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
        owned = {id(p) for g in optimizer.param_groups for p in g['params']}
        before = [p.detach().clone() for p in restored.parameters()]
        update(restored, optimizer)
        delta = max((p.detach()-b).abs().max().item() for p,b in zip(restored.parameters(),before))
        error = max((p.detach()-q.detach()).abs().max().item() for p,q in zip(model.parameters(),restored.parameters()))
        rows.append(dict(arm=arm, owner_matches=owned=={id(p) for p in restored.parameters()},
                         actual_delta=delta, replay_max_error=error))
    return dict(steps=steps, rows=rows, parameters=model.num_params(), lr=.003)


def summarize(r):
    return 'arm owner_matches actual_max_delta replay_max_error\n' + '\n'.join(
        f"{v['arm']} {v['owner_matches']} {v['actual_delta']:.9f} {v['replay_max_error']:.9f}" for v in r['rows'])


def main(argv=None):
    return cli(44, experiment, summarize, argv)


if __name__ == '__main__':
    main()
