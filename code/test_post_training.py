"""
test_post_training.py -- Checks for the post-training machinery of Chapter 24
(SFT loss masking, Bradley-Terry, the KL-regularised optimum, DPO, group-normalised
policy gradient).

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_post_training.py -q      # ~15 s
"""

import importlib.util
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "post_training", Path(__file__).resolve().parent / "16_post_training.py")
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)

torch.manual_seed(0)
rng = np.random.default_rng(0)


def tiny_setup():
    """A tokenizer over the world's characters and a tiny random GPT."""
    corpus = pt.build_corpus(np.random.default_rng(1), 3000)
    tok = pt.ChatTokenizer(sorted(set(corpus)))
    cfg = pt.GPTConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1,
                       d_ff=64, max_seq_len=64)
    return tok, pt.GPT(cfg)


# --- Bradley-Terry loss: gradient signs ---------------------------------------
def test_bradley_terry_gradient_signs():
    r_w = torch.tensor([0.3, -1.0, 2.0], requires_grad=True)
    r_l = torch.tensor([0.1, 0.5, 2.5], requires_grad=True)
    loss = pt.bradley_terry_loss(r_w, r_l)
    loss.backward()
    # d/dr_w [-log sigma(r_w - r_l)] = -(1 - sigma(d)) < 0 ; d/dr_l = +(1 - sigma(d)) > 0
    assert (r_w.grad < 0).all() and (r_l.grad > 0).all()
    d = (r_w - r_l).detach()
    expected = -(1 - torch.sigmoid(d)) / 3                              # mean over 3 pairs
    assert torch.allclose(r_w.grad, expected, atol=1e-6)
    assert torch.allclose(r_l.grad, -expected, atol=1e-6)
    # the loss equals -log sigma(r_w - r_l) averaged
    assert loss.item() == pytest.approx(float(-F.logsigmoid(d).mean()), abs=1e-7)


def test_bradley_terry_probability_form():
    # P(w > l) = sigma(r_w - r_l) = exp(r_w) / (exp(r_w) + exp(r_l))
    r_w, r_l = 1.3, -0.4
    p = math.exp(r_w) / (math.exp(r_w) + math.exp(r_l))
    assert p == pytest.approx(1 / (1 + math.exp(-(r_w - r_l))), abs=1e-12)


# --- SFT loss mask ---------------------------------------------------------------
def test_loss_mask_zero_on_prompt_and_padding():
    tok, _ = tiny_setup()
    ids, mask = pt.build_sft_batch(tok, [("sort 3 1 2", "1 2 3"), ("sort 9 8", "8 9")])
    for row in range(2):
        r = ids[row].tolist()
        a_pos = r.index(tok.A)
        e_pos = r.index(tok.E)
        assert mask[row, :a_pos + 1].sum() == 0                          # U, prompt, A carry no loss
        assert (mask[row, a_pos + 1:e_pos + 1] == 1).all()               # answer tokens and E do
        assert mask[row, e_pos + 1:].sum() == 0                          # padding does not
    assert ids[1, -1] == tok.PAD                                          # shorter row is padded


def test_masked_loss_is_the_mean_nll_over_answer_positions_only():
    tok, model = tiny_setup()
    ids, mask = pt.build_sft_batch(tok, [("sort 3 1 2", "1 2 3")])
    model.eval()
    with torch.no_grad():
        loss = pt.masked_lm_loss(model, ids, mask).item()
        logits = model(ids[:, :-1])
    nll = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="none")
    m = mask[:, 1:].flatten()
    assert loss == pytest.approx(float((nll * m).sum() / m.sum()), abs=1e-6)
    full = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).item()
    assert full != pytest.approx(loss, abs=1e-6)                         # prompt positions would change it
    # corrupting the prompt *targets* (labels the mask zeroes) leaves the masked loss unchanged:
    # A stub model returns the same logits whatever its input, so only the labels change and
    # masked_lm_loss itself must ignore the corrupted prompt targets.
    ids2 = ids.clone()
    a_pos = ids[0].tolist().index(tok.A)
    ids2[0, 2:a_pos] = tok.stoi["s"]                                      # positions 2..A-1 are prompt targets
    assert not torch.equal(ids2, ids)
    fixed = lambda _ids: logits                                           # noqa: E731
    assert pt.masked_lm_loss(fixed, ids2, mask).item() == pytest.approx(loss, abs=1e-6)
    ids3 = ids.clone()                                                     # corrupting an ANSWER target must change it
    ids3[0, a_pos + 1] = tok.stoi["s"]
    assert pt.masked_lm_loss(fixed, ids3, mask).item() != pytest.approx(loss, abs=1e-6)


# --- DPO loss on hand-built log-probs ----------------------------------------------
def test_dpo_loss_matches_closed_form():
    beta = 0.3
    pi_w, pi_l = torch.tensor([-2.0, -1.0]), torch.tensor([-5.0, -2.5])
    ref_w, ref_l = torch.tensor([-2.5, -1.2]), torch.tensor([-4.0, -2.0])
    loss, margin = pt.dpo_loss(pi_w, pi_l, ref_w, ref_l, beta)
    delta = (pi_w - ref_w) - (pi_l - ref_l)                                # [1.5, -0.3]
    expected = -torch.log(torch.sigmoid(beta * delta)).mean()
    assert torch.allclose(margin, beta * delta)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-7)
    # at pi = pi_ref the loss is log 2 and the gradient pushes chosen up, rejected down
    pw = ref_w.clone().requires_grad_(True)
    pl = ref_l.clone().requires_grad_(True)
    l0, _ = pt.dpo_loss(pw, pl, ref_w, ref_l, beta)
    assert l0.item() == pytest.approx(math.log(2), abs=1e-7)
    l0.backward()
    assert (pw.grad < 0).all() and (pl.grad > 0).all()
    assert torch.allclose(pw.grad, torch.full_like(pw, -beta * 0.5 / 2))   # -beta (1 - sigma(0)) / n


# --- closed-form optimum of E[r] - beta KL(pi || pi_ref) ----------------------------
def kl(p, q):
    return float(np.sum(p * np.log(p / q)))


def test_closed_form_optimal_policy_maximizes_objective():
    beta = 0.5
    pi_ref = np.array([0.4, 0.3, 0.2, 0.1])
    r = np.array([1.0, 0.0, 2.0, -1.0])
    pi_star = pi_ref * np.exp(r / beta)
    Z = pi_star.sum()
    pi_star /= Z
    J = lambda p: float(np.sum(p * r)) - beta * kl(p, pi_ref)  # noqa: E731
    j_star = J(pi_star)
    # (i) the optimum equals beta log Z exactly
    assert j_star == pytest.approx(beta * math.log(Z), abs=1e-10)
    # (ii) no other distribution on a dense grid + random draws beats it
    best_other = -np.inf
    g = np.linspace(0.02, 0.94, 24)
    for a in g:
        for b in g:
            for c in g:
                d = 1 - a - b - c
                if d > 0.01:
                    best_other = max(best_other, J(np.array([a, b, c, d])))
    for _ in range(5000):
        best_other = max(best_other, J(rng.dirichlet(np.ones(4))))
    assert best_other <= j_star + 1e-9
    # (iii) inverting: r = beta log(pi*/pi_ref) + beta log Z, so differences of r are beta log-ratios
    assert np.allclose(beta * np.log(pi_star / pi_ref) + beta * math.log(Z), r)


# --- group-normalised advantages -------------------------------------------------
def test_group_normalized_advantages_sum_to_zero():
    R = torch.tensor(rng.normal(size=(6, 8)), dtype=torch.float)
    A = pt.group_normalize(R)
    assert torch.allclose(A.sum(1), torch.zeros(6), atol=1e-5)
    assert torch.allclose(A.std(1), torch.ones(6), atol=1e-3)
    # a constant group (all samples equal) gives zero advantage, not NaN
    A0 = pt.group_normalize(torch.ones(2, 4))
    assert torch.allclose(A0, torch.zeros(2, 4)) and not torch.isnan(A0).any()


# --- exact per-position KL is zero against itself and matches a by-hand value -------
def test_completion_logprobs_kl():
    tok, model = tiny_setup()
    ids, mask = pt.build_sft_batch(tok, [("sort 3 1 2", "1 2 3")])
    model.eval()
    seq_logp, mean_logp, kl_self = pt.completion_logprobs(model, ids, mask, ref_model=model)
    assert kl_self.abs().item() < 1e-6
    n_targets = int(mask[:, 1:].sum())
    assert mean_logp.item() == pytest.approx(seq_logp.item() / n_targets, abs=1e-6)
    other = deepcopy(model)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(0.05 * torch.randn_like(p))
    _, _, kl_other = pt.completion_logprobs(model, ids, mask, ref_model=other)
    assert kl_other.item() > 0
    # by hand: sum over completion targets of sum_v p(v) (log p(v) - log q(v))
    with torch.no_grad():
        lp = model(ids[:, :-1]).log_softmax(-1)
        lq = other(ids[:, :-1]).log_softmax(-1)
    by_hand = ((lp.exp() * (lp - lq)).sum(-1) * mask[:, 1:]).sum()
    assert kl_other.item() == pytest.approx(by_hand.item(), rel=1e-5)


# --- one short RL run increases the reward ----------------------------------------
def test_short_rl_run_increases_reward():
    torch.manual_seed(0)
    tok, policy = tiny_setup()
    ref = deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    def reward_fn(seqs, texts, xs_list):                                  # +1 per '7' in the answer
        return [float(t.count("7")) for t in texts]

    pool = [pt.random_list(np.random.default_rng(3)) for _ in range(64)]
    hist = pt.rl_train(policy, ref, tok, reward_fn, pool, steps=25, B=4, G=8, beta=0.0, lr=3e-3,
                       rng=np.random.default_rng(0), log_every=1000)
    first = np.mean([h["reward"] for h in hist[:5]])
    last = np.mean([h["reward"] for h in hist[-5:]])
    assert last > first + 0.5, (first, last)
    assert hist[-1]["kl"] > hist[0]["kl"]                                 # the policy moved away from ref


# --- the recorded pre-training window sampler ------------------------------------
def test_pretrain_windows_use_the_recorded_range():
    # Chapter 24's numbers were recorded with starts drawn from 0..N-T-2. A seeded draw must
    # match that formula exactly, or every pre-training batch (and every number) changes.
    data = torch.arange(1000)
    T, B = 48, 64
    g = torch.Generator().manual_seed(0)
    x, y = pt.get_batch(data, T, B, generator=g)
    starts = torch.randint(len(data) - T - 1, (B,), generator=torch.Generator().manual_seed(0))
    assert torch.equal(x[:, 0], starts) and torch.equal(y, x + 1)
    assert x.shape == (B, T)
