"""
16_post_training.py -- Every number and figure quoted in Chapter 24
(Post-training: from language model to assistant).

Run:
    OMP_NUM_THREADS=4 python code/16_post_training.py                 # ~2.5 minutes on CPU
    OMP_NUM_THREADS=4 python code/16_post_training.py --cache ckpt_pt # reuse base/SFT checkpoints

Stages, in chapter order:
    24.1  base LM: pre-train the Chapter 19 lab GPT on a tiny synthetic "web" about lists of digits
    24.3  SFT with loss masking on "<|user|>sort 4 1 3<|assistant|>1 3 4<|end|>" (from base vs. from scratch)
    24.4  preference pairs from a lazy rater + Bradley-Terry reward model
    24.6  RL against the reward model: GRPO-style REINFORCE with a KL penalty, two betas
    24.7  DPO on the same preference pairs
    24.8  RLVR: the exact-match checker as the reward, no reward model
Figures written to tutorial/figures/:
    post_sft_accuracy.png, post_rl_reward_kl.png, post_dpo_vs_rl.png
"""

import argparse
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lab_gpt"))
from my_gpt import GPT, GPTConfig  # noqa: E402
from train_gpt import CharTokenizer, lr_at, make_optimizer  # noqa: E402


def get_batch(data, block_size, batch_size, generator=None):
    """Random (B, T) training windows and their shifted targets, with the window range this
    chapter's numbers were recorded with: starts 0..N-T-2. Chapter 19's `train_gpt.get_batch`
    later widened the range by one (sampler v2, starts 0..N-T-1, which adds the last legal
    window). One extra start changes every seeded draw, so Chapter 24 keeps its own copy; on a
    400,001-character corpus the missing window is irrelevant to what the model learns."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)  # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])                               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])                       # (B, T)
    return x, y

FIG = HERE.parent / "tutorial" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e5bd8"
MUTED, GRID = "#898781", "#e1e0d9"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": "#333", "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

torch.manual_seed(0)
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# 24.1  A tiny world: web sentences about lists of digits
# ---------------------------------------------------------------------------
MIN_LEN, MAX_LEN = 3, 6          # list lengths everywhere (digits 0-9, repeats allowed)
TEMPLATE_P = [0.35, 0.35, 0.10, 0.10, 0.05, 0.05]


def random_list(rng, lo=MIN_LEN, hi=MAX_LEN):
    n = int(rng.integers(lo, hi + 1))
    return [int(d) for d in rng.integers(0, 10, size=n)]


def fmt(xs):
    return " ".join(str(x) for x in xs)


def pretrain_sentence(rng):
    """One 'web sentence' about a random list. Six templates; two of them involve sorting."""
    xs = random_list(rng)
    k = int(rng.choice(6, p=TEMPLATE_P))
    if k == 0:
        return f"numbers {fmt(xs)} ascending {fmt(sorted(xs))} ."
    if k == 1:
        return f"sort {fmt(xs)} gives {fmt(sorted(xs))} ."
    if k == 2:
        return f"numbers {fmt(xs)} descending {fmt(sorted(xs, reverse=True))} ."
    if k == 3:
        return f"numbers {fmt(xs)} largest {max(xs)} ."
    if k == 4:
        return f"numbers {fmt(xs)} smallest {min(xs)} ."
    return f"numbers {fmt(xs)} count {len(xs)} ."


def build_corpus(rng, n_chars):
    parts, total = [], 0
    while total < n_chars:
        s = pretrain_sentence(rng)
        parts.append(s)
        total += len(s) + 1
    return " ".join(parts)


SPECIALS = ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"]


class ChatTokenizer(CharTokenizer):
    """Chapter 19's character tokenizer plus four special tokens (one id each, never split)."""

    def __init__(self, chars):
        super().__init__(list(chars) + SPECIALS)
        self.U, self.A, self.E, self.PAD = (self.stoi[s] for s in SPECIALS)

    def encode_chat(self, prompt, answer=None):
        """The chat template: <|user|> prompt <|assistant|> [answer <|end|>]."""
        ids = [self.U] + self.encode(prompt) + [self.A]
        if answer is not None:
            ids += self.encode(answer) + [self.E]
        return ids

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids if i != self.PAD)


def sort_prompt(xs):
    return f"sort {fmt(xs)}"


def sort_answer(xs):
    return fmt(sorted(xs))


def is_correct(xs, text):
    """The true criterion: exact match with the sorted list."""
    return text == sort_answer(xs)


def is_sorted_text(text):
    """The lazy rater's check: single digits separated by spaces, in non-decreasing order, non-empty.
    It never looks at the prompt, so it cannot tell whether the digits are the right ones."""
    toks = text.split(" ")
    if not toks or any(not (len(t) == 1 and t.isdigit()) for t in toks):
        return False
    vals = [int(t) for t in toks]
    return all(a <= b for a, b in zip(vals, vals[1:]))


# ---------------------------------------------------------------------------
# training loops: pre-training and SFT
# ---------------------------------------------------------------------------
def pretrain(model, data, steps, block, batch, lr, log_every=100):
    """Chapter 19's loop in miniature: AdamW groups, warmup + cosine, clipping, next-token CE."""
    opt = make_optimizer(model, lr, weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    model.train()
    t0 = time.time()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, lr, lr / 10, warmup=50, total_steps=steps)
        x, y = get_batch(data, block, batch, generator=g)              # (B, T), (B, T)
        logits = model(x)                                               # (B, T, V)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())       # every position is a target
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0 or step == 0:
            print(f"   pretrain step {step + 1:4d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}s)")
    return loss.item()


def build_sft_batch(tok, examples):
    """examples: list of (prompt_str, answer_str) -> ids (B, T), loss mask (B, T).

    Row      : U p1 .. pn A a1 .. am E PAD ...
    Mask row : 1 exactly on the assistant tokens a1 .. am and E, 0 on U, prompt, A and padding.
    The loss is taken at positions whose *target* has mask 1 (see masked_lm_loss)."""
    rows, masks = [], []
    for prompt, answer in examples:
        p = tok.encode_chat(prompt)                                     # U + prompt + A
        a = tok.encode(answer) + [tok.E]                                 # answer + E
        rows.append(p + a)
        masks.append([0] * len(p) + [1] * len(a))
    T = max(len(r) for r in rows)
    ids = torch.full((len(rows), T), tok.PAD, dtype=torch.long)         # (B, T)
    mask = torch.zeros(len(rows), T)                                    # (B, T)
    for i, (r, m) in enumerate(zip(rows, masks)):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(m)] = torch.tensor(m, dtype=torch.float)
    return ids, mask


def masked_lm_loss(model, ids, mask):
    """Average cross-entropy over the positions whose target token has mask 1."""
    logits = model(ids[:, :-1])                                         # (B, T-1, V)
    targets = ids[:, 1:]                                                # (B, T-1)
    m = mask[:, 1:]                                                     # (B, T-1): mask of the targets
    nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(m)
    return (nll * m).sum() / m.sum()


def sft(model, tok, examples, steps, batch, lr, eval_fn=None, eval_at=(), rng=None):
    opt = make_optimizer(model, lr, weight_decay=0.0)
    history = []
    if eval_fn is not None and 0 in eval_at:
        history.append((0, eval_fn(model)))
    model.train()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, lr, lr / 10, warmup=20, total_steps=steps)
        idx = rng.integers(0, len(examples), size=batch)
        ids, mask = build_sft_batch(tok, [examples[i] for i in idx])
        loss = masked_lm_loss(model, ids, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if eval_fn is not None and (step + 1) in eval_at:
            history.append((step + 1, eval_fn(model)))
            model.train()
    return history


# ---------------------------------------------------------------------------
# generation and evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_batch(model, prompt_ids, max_new, temperature, stop_id, pad_id):
    """prompt_ids: (B, Tp), all rows the same length (no padding needed). Returns completions
    (B, L<=max_new); everything after a row's first stop token is pad_id."""
    model.eval()
    cache = model.new_cache()
    logits = model(prompt_ids, cache)[:, -1]                            # (B, V)
    out, done = [], torch.zeros(prompt_ids.size(0), dtype=torch.bool)
    for _ in range(max_new):
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)                       # (B, 1) greedy
        else:
            nxt = torch.multinomial((logits / temperature).softmax(-1), 1)   # (B, 1) sample
        nxt = nxt.masked_fill(done[:, None], pad_id)
        out.append(nxt)
        done |= nxt[:, 0] == stop_id
        if bool(done.all()):
            break
        logits = model(nxt, cache)[:, -1]
    return torch.cat(out, dim=1)                                        # (B, L)


def completion_text(tok, comp_ids):
    ids = []
    for i in comp_ids:
        if i == tok.E or i == tok.PAD:
            break
        ids.append(int(i))
    return tok.decode(ids)


def group_by_len(lists):
    groups = {}
    for i, xs in enumerate(lists):
        groups.setdefault(len(xs), []).append(i)
    return groups


@torch.no_grad()
def sample_sorting(model, tok, lists, G=1, temperature=0.0, max_new=16):
    """G completions per list (prompts of equal length are batched). Returns, per list,
    a list of G (prompt_ids, completion_ids) pairs."""
    results = [None] * len(lists)
    for n, idxs in group_by_len(lists).items():
        prompts = torch.tensor([tok.encode_chat(sort_prompt(lists[i])) for i in idxs])  # (b, Tp)
        prompts = prompts.repeat_interleave(G, dim=0)                   # (b*G, Tp)
        comps = generate_batch(model, prompts, max_new, temperature, tok.E, tok.PAD)
        for j, i in enumerate(idxs):
            results[i] = [(prompts[j * G + g].tolist(), comps[j * G + g].tolist()) for g in range(G)]
    return results


@torch.no_grad()
def chat_accuracy(model, tok, lists, temperature=0.0, G=1):
    res = sample_sorting(model, tok, lists, G=G, temperature=temperature)
    ok = [is_correct(xs, completion_text(tok, c)) for xs, r in zip(lists, res) for _, c in r]
    return float(np.mean(ok))


@torch.no_grad()
def raw_continuation(model, tok, text, max_new=36):
    # characters outside the vocabulary (the '?' in 'sort 4 1 3 ?') are dropped, not encoded
    ids = torch.tensor([[tok.stoi[c] for c in text if c in tok.stoi]])
    out = generate_batch(model, ids, max_new, 0.0, stop_id=-1, pad_id=tok.PAD)
    return tok.decode(out[0].tolist())


@torch.no_grad()
def pretrain_format_accuracy(model, tok, lists):
    """Prompt with the pre-training phrasing 'sort 4 1 3 gives' and read the digits up to ' .'."""
    ok = []
    for n, idxs in group_by_len(lists).items():
        prompts = torch.tensor([tok.encode(f"sort {fmt(lists[i])} gives") for i in idxs])
        out = generate_batch(model, prompts, 2 * n + 2, 0.0, stop_id=tok.stoi["."], pad_id=tok.PAD)
        for j, i in enumerate(idxs):
            text = tok.decode([t for t in out[j].tolist() if t != tok.stoi["."]]).strip()
            ok.append(text == sort_answer(lists[i]))
    return float(np.mean(ok))


# ---------------------------------------------------------------------------
# 24.4  reward model
# ---------------------------------------------------------------------------
class RewardModel(nn.Module):
    """A copy of the GPT body with a scalar head read at the last real token (the <|end|>)."""

    def __init__(self, gpt):
        super().__init__()
        self.body = deepcopy(gpt)
        self.head = nn.Linear(gpt.cfg.d_model, 1)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, ids, lengths):
        B, T = ids.shape
        x = self.body.embed(ids)                                         # (B, T, d)
        cos, sin = self.body.cos[:T], self.body.sin[:T]
        for block in self.body.blocks:
            x = block(x, cos, sin)
        h = self.body.norm(x)                                            # (B, T, d)
        last = h[torch.arange(B), lengths - 1]                           # (B, d) state at the last real token
        return self.head(last).squeeze(-1)                               # (B,) scalar reward


def bradley_terry_loss(r_chosen, r_rejected):
    """-log sigma(r_w - r_l), averaged over pairs."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def pad_sequences(seqs, pad_id):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids, torch.tensor([len(s) for s in seqs])


def full_sequence(tok, prompt_ids, comp_ids):
    """prompt + completion up to and including <|end|> (an unfinished completion gets no <|end|>)."""
    seq = list(prompt_ids)
    for t in comp_ids:
        if t == tok.PAD:
            break
        seq.append(int(t))
        if t == tok.E:
            break
    return seq


@torch.no_grad()
def reward_scores(rm, tok, seqs):
    ids, lengths = pad_sequences(seqs, tok.PAD)
    rm.eval()
    return rm(ids, lengths)


def train_reward_model(rm, tok, pairs, steps, batch, lr, rng):
    """pairs: list of (chosen_seq, rejected_seq) token lists."""
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.0)
    rm.train()
    for step in range(steps):
        idx = rng.integers(0, len(pairs), size=batch)
        seqs = [pairs[i][0] for i in idx] + [pairs[i][1] for i in idx]
        ids, lengths = pad_sequences(seqs, tok.PAD)
        r = rm(ids, lengths)                                             # (2B,)
        loss = bradley_terry_loss(r[:batch], r[batch:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return loss.item()


@torch.no_grad()
def pairwise_accuracy(rm, tok, pairs):
    r_w = reward_scores(rm, tok, [p[0] for p in pairs])
    r_l = reward_scores(rm, tok, [p[1] for p in pairs])
    return float((r_w > r_l).float().mean())


# ---------------------------------------------------------------------------
# 24.6  policy gradient with group-normalised advantages and a KL penalty
# ---------------------------------------------------------------------------
def group_normalize(rewards, eps=1e-6):
    """rewards (B, G) -> advantages (B, G): zero mean and unit std within each prompt's group."""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (std + eps)


def completion_logprobs(model, ids, comp_mask, ref_model=None):
    """ids (B, T): prompt + completion (+E) + pad; comp_mask (B, T): 1 on completion tokens.
    Returns per-sequence sum_t log pi(y_t | ...), per-sequence mean, and (if ref_model) the exact
    per-position KL(pi_t || ref_t) over the vocabulary, summed over completion positions."""
    logits = model(ids[:, :-1])                                         # (B, T-1, V)
    logp = logits.log_softmax(-1)                                       # (B, T-1, V)
    targets = ids[:, 1:]                                                # (B, T-1)
    m = comp_mask[:, 1:]                                                # (B, T-1)
    tok_logp = logp.gather(-1, targets[..., None]).squeeze(-1)          # (B, T-1) log pi(y_t | y_<t)
    seq_logp = (tok_logp * m).sum(1)                                    # (B,) sum over completion
    mean_logp = seq_logp / m.sum(1).clamp(min=1)                        # (B,) per-token average
    kl = None
    if ref_model is not None:
        with torch.no_grad():
            ref_logp = ref_model(ids[:, :-1]).log_softmax(-1)           # (B, T-1, V)
        kl_t = (logp.exp() * (logp - ref_logp)).sum(-1)                 # (B, T-1) KL at each position
        kl = (kl_t * m).sum(1)                                          # (B,) nats per sequence
    return seq_logp, mean_logp, kl


def batch_from_samples(tok, lists, samples):
    """Flatten sampled groups into padded ids, completion mask and per-sample metadata."""
    seqs, masks, texts, xs_list = [], [], [], []
    for xs, group in zip(lists, samples):
        for p_ids, c_ids in group:
            seq = full_sequence(tok, p_ids, c_ids)
            seqs.append(seq)
            masks.append([0] * len(p_ids) + [1] * (len(seq) - len(p_ids)))
            texts.append(completion_text(tok, c_ids))
            xs_list.append(xs)
    ids, _ = pad_sequences(seqs, tok.PAD)
    mask = torch.zeros_like(ids, dtype=torch.float)
    for i, m in enumerate(masks):
        mask[i, :len(m)] = torch.tensor(m, dtype=torch.float)
    return ids, mask, seqs, texts, xs_list


def rl_train(policy, ref, tok, reward_fn, lists_pool, steps, B, G, beta, lr, rng, log_every=25, label=""):
    """GRPO-style REINFORCE: G samples per prompt at T=1, group-normalised advantages,
    one on-policy gradient step per batch, fixed-prefix KL surrogate (not the full sequence-KL gradient).
    reward_fn(seqs, texts, xs_list) -> list of floats. Returns a history of dicts."""
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    hist, t0 = [], time.time()
    for step in range(steps):
        batch_lists = [lists_pool[i] for i in rng.integers(0, len(lists_pool), size=B)]
        samples = sample_sorting(policy, tok, batch_lists, G=G, temperature=1.0)
        ids, mask, seqs, texts, xs_list = batch_from_samples(tok, batch_lists, samples)
        R = torch.tensor(reward_fn(seqs, texts, xs_list), dtype=torch.float).view(B, G)   # (B, G)
        adv = group_normalize(R).view(-1)                               # (B*G,)
        policy.train()
        seq_logp, _, kl = completion_logprobs(policy, ids, mask, ref)
        loss = -(adv * seq_logp).mean() + beta * kl.mean()              # REINFORCE + KL penalty
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = dict(step=step + 1, reward=R.mean().item(), kl=kl.mean().item(),
                   acc=float(np.mean([is_correct(x, t) for x, t in zip(xs_list, texts)])),
                   sorted=float(np.mean([is_sorted_text(t) for t in texts])),
                   length=float(mask.sum(1).mean().item()))
        hist.append(rec)
        if (step + 1) % log_every == 0 or step == 0:
            print(f"   {label} step {rec['step']:3d}  reward {rec['reward']:+.3f}  KL {rec['kl']:.2f}  "
                  f"true acc {rec['acc']:.3f}  sorted {rec['sorted']:.3f}  len {rec['length']:.1f}  "
                  f"({time.time() - t0:.0f}s)")
    return hist


# ---------------------------------------------------------------------------
# 24.7  DPO
# ---------------------------------------------------------------------------
def dpo_loss(pi_logp_w, pi_logp_l, ref_logp_w, ref_logp_l, beta):
    """-log sigma( beta * [ (log pi_w - log ref_w) - (log pi_l - log ref_l) ] ); also the margin."""
    margin = beta * ((pi_logp_w - ref_logp_w) - (pi_logp_l - ref_logp_l))
    return -F.logsigmoid(margin).mean(), margin


def seqs_to_batch(tok, seqs, prompt_lens):
    ids, _ = pad_sequences(seqs, tok.PAD)
    mask = torch.zeros_like(ids, dtype=torch.float)
    for i, (s, pl) in enumerate(zip(seqs, prompt_lens)):
        mask[i, pl:len(s)] = 1.0
    return ids, mask


def train_dpo(policy, ref, tok, pairs, prompt_lens, steps, batch, beta, lr, rng, log_every=25,
              per_token=False, label="DPO"):
    """DPO on (chosen, rejected) pairs. per_token=False: sequence log-probs are sums over tokens
    (the paper's form); True: per-token averages (length-normalised)."""
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    ref.eval()
    hist, t0 = [], time.time()
    for step in range(steps):
        idx = rng.integers(0, len(pairs), size=batch)
        seqs = [pairs[i][0] for i in idx] + [pairs[i][1] for i in idx]
        pl = [prompt_lens[i] for i in idx] * 2
        ids, mask = seqs_to_batch(tok, seqs, pl)
        policy.train()
        pi_sum, pi_mean, _ = completion_logprobs(policy, ids, mask)
        with torch.no_grad():
            ref_sum, ref_mean, _ = completion_logprobs(ref, ids, mask)
        pi_logp, ref_logp = (pi_mean, ref_mean) if per_token else (pi_sum, ref_sum)
        loss, margin = dpo_loss(pi_logp[:batch], pi_logp[batch:], ref_logp[:batch], ref_logp[batch:], beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        hist.append(dict(step=step + 1, loss=loss.item(), margin=margin.mean().item(),
                         ordered=(margin > 0).float().mean().item(),
                         logp_w=pi_sum[:batch].mean().item(), logp_l=pi_sum[batch:].mean().item(),
                         ref_w=ref_sum[:batch].mean().item(), ref_l=ref_sum[batch:].mean().item()))
        if (step + 1) % log_every == 0 or step == 0:
            h = hist[-1]
            print(f"   {label} step {step + 1:3d}  loss {h['loss']:.3f}  margin {h['margin']:+.3f}  "
                  f"pairs ordered {h['ordered']:.2f}  mean log pi(chosen) {h['logp_w']:+.2f} (ref {h['ref_w']:+.2f})  "
                  f"log pi(rejected) {h['logp_l']:+.2f} (ref {h['ref_l']:+.2f})  ({time.time() - t0:.0f}s)")
    return hist


@torch.no_grad()
def evaluate_policy(policy, ref, rm, tok, lists, G=4):
    """G samples per prompt at T=1: RM reward, true accuracy, rater proxy, KL to ref, length; greedy acc."""
    samples = sample_sorting(policy, tok, lists, G=G, temperature=1.0)
    ids, mask, seqs, texts, xs_list = batch_from_samples(tok, lists, samples)
    policy.eval()
    _, _, kl = completion_logprobs(policy, ids, mask, ref)
    r = reward_scores(rm, tok, seqs)
    return dict(reward=r.mean().item(), kl=kl.mean().item(),
                acc=float(np.mean([is_correct(x, t) for x, t in zip(xs_list, texts)])),
                sorted=float(np.mean([is_sorted_text(t) for t in texts])),
                length=float(mask.sum(1).mean().item()),
                greedy_acc=chat_accuracy(policy, tok, lists))


def show_samples(model, tok, lists, n=3, indent="      "):
    for xs in lists[:n]:
        r = sample_sorting(model, tok, [xs], G=1)[0][0]
        print(f"{indent}{sort_prompt(xs)!r:22s} -> {completion_text(tok, r[1])!r:16s} (true {sort_answer(xs)!r})")


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_sft(hist_base, hist_scratch, base_own_fmt):
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot([s for s, _ in hist_base], [a for _, a in hist_base], "o-", color=BLUE, label="SFT from the base model")
    ax.plot([s for s, _ in hist_scratch], [a for _, a in hist_scratch], "s-", color=ORANGE, label="SFT from random init")
    ax.axhline(base_own_fmt, color=MUTED, ls="--", lw=1, label="base model, pre-training phrasing")
    ax.set_xlabel("SFT step (batch 64, 256 examples)")
    ax.set_ylabel("exact-match accuracy\n(greedy, 240 held-out prompts)")
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "post_sft_accuracy.png")
    plt.close(fig)


def smooth(xs, w=10):
    xs = np.asarray(xs, dtype=float)
    return np.array([xs[max(0, i - w + 1):i + 1].mean() for i in range(len(xs))])


def fig_rl(rl_hists, rlvr_hist, betas):
    """Per-step batches are 64 samples, so every curve is a 10-step running mean (raw values faint)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    runs = [(f"β={betas[0]} (reward model)", rl_hists[betas[0]], ORANGE),
            (f"β={betas[1]} (reward model)", rl_hists[betas[1]], BLUE),
            (f"β={betas[1]} (RLVR, checker)", rlvr_hist, AQUA)]
    for name, h, c in runs:
        s = [r["step"] for r in h]
        for ax, key in zip(axes, ("reward", "kl", "acc")):
            if key == "reward" and "RLVR" in name:
                continue                                                  # RLVR never sees the RM
            ax.plot(s, [r[key] for r in h], color=c, lw=0.6, alpha=0.25)
            ax.plot(s, smooth([r[key] for r in h]), color=c, lw=1.6, label=name)
    axes[0].set_title("reward-model score of the samples")
    axes[1].set_title("KL(π ‖ π_ref), nats per answer")
    axes[2].set_title("true accuracy of the samples (T=1)")
    for ax in axes:
        ax.set_xlabel("RL step (8 prompts × 8 samples)")
        ax.grid(color=GRID, lw=0.6)
    axes[2].set_ylim(0, 1.0)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    axes[2].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "post_rl_reward_kl.png")
    plt.close(fig)


def fig_compare(results):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    colors = [MUTED, ORANGE, BLUE, PURPLE, AQUA]
    markers = ["o", "s", "s", "D", "^"]
    for (name, ev), c, mk in zip(results.items(), colors, markers):
        axes[0].scatter(ev["kl"], ev["reward"], color=c, marker=mk, s=42, label=name, zorder=3)
        axes[1].scatter(ev["kl"], ev["acc"], color=c, marker=mk, s=42, label=name, zorder=3)
    axes[0].set_xlabel("KL to the SFT reference (nats per answer)")
    axes[0].set_ylabel("reward-model score (T=1 samples)")
    axes[1].set_xlabel("KL to the SFT reference (nats per answer)")
    axes[1].set_ylabel("true accuracy (T=1 samples)")
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.grid(color=GRID, lw=0.6)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "post_dpo_vs_rl.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# worked examples quoted in the chapter (hand-checkable)
# ---------------------------------------------------------------------------
def worked_examples():
    print("=== Worked examples ===")
    # entropy floor of the synthetic web: template choice + length choice + the random input digits
    h_template = -sum(q * np.log(q) for q in TEMPLATE_P)
    n_vals = np.arange(MIN_LEN, MAX_LEN + 1)
    h_len = np.log(len(n_vals))
    nats = h_template + h_len + n_vals.mean() * np.log(10)
    # characters per sentence (+1 for the separating space), averaged over templates and lengths
    chars = 0.0
    for n in n_vals:
        per_t = [len(f"numbers {' '.join('0' * n)} ascending {' '.join('0' * n)} ."), len(f"sort {' '.join('0' * n)} gives {' '.join('0' * n)} ."),
                 len(f"numbers {' '.join('0' * n)} descending {' '.join('0' * n)} ."), len(f"numbers {' '.join('0' * n)} largest 0 ."),
                 len(f"numbers {' '.join('0' * n)} smallest 0 ."), len(f"numbers {' '.join('0' * n)} count 0 .")]
        chars += sum(q * (c + 1) for q, c in zip(TEMPLATE_P, per_t)) / len(n_vals)
    print(f"entropy floor of the synthetic web: ({h_template:.3f} + {h_len:.3f} + {n_vals.mean():.1f} x ln 10) nats per sentence "
          f"/ {chars:.1f} chars per sentence = {nats / chars:.3f} nats per character")
    # group-normalised advantages for a group of 8 with 3 correct answers
    adv = group_normalize(torch.tensor([[1.0, 1, 1, 0, 0, 0, 0, 0]]))[0]
    print(f"group of 8 with rewards [1 1 1 0 0 0 0 0]: advantages {np.round(adv.numpy(), 3)} (sum {adv.sum().item():+.1e}; torch.std is the unbiased n-1 form)")
    # Bradley-Terry on one pair
    r_w, r_l = torch.tensor([1.3], requires_grad=True), torch.tensor([-0.4], requires_grad=True)
    loss = bradley_terry_loss(r_w, r_l)
    loss.backward()
    d = (r_w - r_l).item()
    print(f"Bradley-Terry: r_w = 1.3, r_l = -0.4, delta = {d:.1f}; P(w > l) = sigma(delta) = {torch.sigmoid(torch.tensor(d)).item():.4f}; "
          f"loss = -log sigma = {loss.item():.4f}; dloss/dr_w = {r_w.grad.item():+.4f}, dloss/dr_l = {r_l.grad.item():+.4f}")
    # the KL-regularised optimum on four outcomes
    beta = 0.5
    pi_ref = np.array([0.4, 0.3, 0.2, 0.1])
    r = np.array([1.0, 0.0, 2.0, -1.0])
    w = pi_ref * np.exp(r / beta)
    Z = w.sum()
    pi_star = w / Z
    J = lambda p: float((p * r).sum() - beta * (p * np.log(p / pi_ref)).sum())  # noqa: E731
    dir_rng = np.random.default_rng(0)   # one generator: 20,000 different distributions
    best = max(J(dir_rng.dirichlet(np.ones(4))) for _ in range(20000))
    print(f"closed-form optimum, beta = {beta}: pi_ref = {pi_ref}, r = {r}")
    print(f"   pi_ref * exp(r/beta) = {np.round(w, 4)}, Z = {Z:.4f}, pi* = {np.round(pi_star, 4)}")
    print(f"   J(pi*) = E[r] - beta KL = {(pi_star * r).sum():.4f} - {beta:.1f} x {(pi_star * np.log(pi_star / pi_ref)).sum():.4f} = {J(pi_star):.4f} = beta log Z = {beta * np.log(Z):.4f}")
    print(f"   J(pi_ref) = {J(pi_ref):.4f}; best of 20,000 random distributions = {best:.4f} (never above J(pi*))")
    print(f"   greedy policy (all mass on argmax r): J = {r.max() - beta * np.log(1 / pi_ref[r.argmax()]):.4f}")
    print(f"   invert: beta log(pi*/pi_ref) + beta log Z = {np.round(beta * np.log(pi_star / pi_ref) + beta * np.log(Z), 4)} = r")
    # DPO loss on hand-built log-probs
    pi_w, pi_l, ref_w, ref_l = -2.0, -5.0, -2.5, -4.0
    margin = 0.1 * ((pi_w - ref_w) - (pi_l - ref_l))
    print(f"DPO: beta = 0.1, log pi(y_w) = {pi_w}, log pi_ref(y_w) = {ref_w}, log pi(y_l) = {pi_l}, log pi_ref(y_l) = {ref_l}")
    print(f"   margin = beta [({pi_w} - {ref_w}) - ({pi_l} - {ref_l})] = {margin:.2f}; loss = -log sigma({margin:.2f}) = "
          f"{-F.logsigmoid(torch.tensor(margin)).item():.4f}; weight on the gradient = sigma(-margin) = {torch.sigmoid(torch.tensor(-margin)).item():.4f}")
    print()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    global FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="directory to save/load the base and SFT checkpoints")
    ap.add_argument("--rl-steps", type=int, default=200)
    ap.add_argument("--rl-lr", type=float, default=5e-5)
    ap.add_argument("--betas", type=float, nargs=2, default=[0.0, 0.2])
    ap.add_argument("--dpo-lr", type=float, default=5e-6)
    ap.add_argument("--dpo-steps", type=int, default=200)
    ap.add_argument("--dpo-beta", type=float, default=0.2)
    ap.add_argument("--stop-after", default="all", choices=["sft", "rm", "rl", "all"])
    ap.add_argument("--out", type=Path, help="write generated artifacts here instead of the author reference paths")
    args = ap.parse_args()
    if args.out is not None:
        FIG = args.out
        args.out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    cache = Path(args.cache) if args.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    worked_examples()

    # ---- 24.1 the world, the tokenizer, the base model ----------------------------------------
    print("=== 24.1 Pre-training on a tiny synthetic 'web' ===")
    corpus = build_corpus(RNG, 400_000)
    chars = sorted(set(corpus))
    tok = ChatTokenizer(chars)
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    print(f"corpus: {len(corpus):,} characters; vocab {tok.vocab_size} = {len(chars)} characters + {len(SPECIALS)} special tokens")
    print(f"first 150 characters: {corpus[:150]!r}")
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2,
                    d_ff=352, max_seq_len=64)
    base = GPT(cfg)
    print(f"model: {base.num_params():,} parameters (Chapter 19 lab GPT: d=128, 4 layers, 4 heads, 2 KV heads)")
    if cache and (cache / "base.pt").exists():
        base.load_state_dict(torch.load(cache / "base.pt"))
        print("   (loaded cached base model)")
    else:
        t = time.time()
        pretrain(base, data, steps=500, block=48, batch=64, lr=2e-3)
        print(f"   pre-training: 500 steps x 64 x 48 = {500 * 64 * 48:,} tokens in {time.time() - t:.0f}s")
        if cache:
            torch.save(base.state_dict(), cache / "base.pt")

    eval_lists = [random_list(RNG) for _ in range(240)]
    print("\n--- what the base model does with a question (greedy continuation) ---")
    for p in ["sort 4 1 3 gives", "sort 4 1 3", "sort 4 1 3 ?", "<|user|>sort 4 1 3<|assistant|>"]:
        if p.startswith("<|user|>"):
            ids = torch.tensor([tok.encode_chat("sort 4 1 3")])
            cont = tok.decode(generate_batch(base, ids, 36, 0.0, stop_id=-1, pad_id=tok.PAD)[0].tolist())
        else:
            cont = raw_continuation(base, tok, p)
        print(f"   {p!r:36s} -> {cont!r}")
    base_own_fmt = pretrain_format_accuracy(base, tok, eval_lists)
    base_chat = chat_accuracy(base, tok, eval_lists)
    print(f"base model on 240 held-out lists: exact-match accuracy in the pre-training phrasing "
          f"('sort .. gives') = {base_own_fmt:.3f}; in the chat format = {base_chat:.3f}")

    # ---- 24.3 SFT ----------------------------------------------------------------------------
    print("\n=== 24.3 Supervised fine-tuning with loss masking ===")
    sft_rng = np.random.default_rng(1)
    sft_lists = [random_list(sft_rng) for _ in range(256)]
    sft_examples = [(sort_prompt(xs), sort_answer(xs)) for xs in sft_lists]
    ids, mask = build_sft_batch(tok, [sft_examples[0]])
    print(f"example 0: prompt {sft_examples[0][0]!r}, answer {sft_examples[0][1]!r}")
    print("   tokens :", [tok.chars[i] for i in ids[0].tolist()])
    print("   mask   :", [int(v) for v in mask[0].tolist()], " (1 = a training target)")
    print(f"   {int(mask.sum())} of {ids.size(1)} tokens carry loss")
    with torch.no_grad():
        full = F.cross_entropy(base(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten()).item()
        masked = masked_lm_loss(base, ids, mask).item()
    print(f"   base model on example 0: loss over all positions {full:.3f}; masked loss (answer only) {masked:.3f}")

    eval_at = (0, 25, 50, 100, 150)
    eval_fn = lambda m: chat_accuracy(m, tok, eval_lists)  # noqa: E731
    sft_model = deepcopy(base)
    if cache and (cache / "sft.pt").exists():
        sft_model.load_state_dict(torch.load(cache / "sft.pt"))
        hist_base, hist_scratch = torch.load(cache / "sft_hist.pt")
        print("   (loaded cached SFT model)")
    else:
        t = time.time()
        hist_base = sft(sft_model, tok, sft_examples, steps=150, batch=64, lr=3e-4,
                        eval_fn=eval_fn, eval_at=eval_at, rng=np.random.default_rng(2))
        t_base = time.time() - t
        scratch = GPT(cfg)
        hist_scratch = sft(scratch, tok, sft_examples, steps=150, batch=64, lr=3e-4,
                           eval_fn=eval_fn, eval_at=eval_at, rng=np.random.default_rng(2))
        print(f"   SFT: 150 steps x 64 examples, {t_base:.0f}s per run")
        if cache:
            torch.save(sft_model.state_dict(), cache / "sft.pt")
            torch.save((hist_base, hist_scratch), cache / "sft_hist.pt")
    print("   chat-format exact-match accuracy (greedy, 240 held-out lists) during SFT:")
    print(f"   {'step':>5} {'from base':>10} {'from scratch':>13}")
    for (s, a), (_, b) in zip(hist_base, hist_scratch):
        print(f"   {s:5d} {a:10.3f} {b:13.3f}")
    sft_greedy = hist_base[-1][1]
    torch.manual_seed(1)
    sft_sample = chat_accuracy(sft_model, tok, eval_lists, temperature=1.0, G=4)
    print(f"SFT model: greedy accuracy {sft_greedy:.3f}; accuracy of T=1 samples {sft_sample:.3f} (4 per prompt)")
    show_samples(sft_model, tok, eval_lists, n=3, indent="   ")
    fig_sft(hist_base, hist_scratch, base_own_fmt)
    print(f"[{time.time() - T0:.0f}s elapsed]")
    if args.stop_after == "sft":
        return

    # ---- 24.4 preference data and the reward model ---------------------------------------------
    print("\n=== 24.4 Preference pairs from a lazy rater, and the Bradley-Terry reward model ===")
    pref_rng = np.random.default_rng(3)
    torch.manual_seed(3)
    pref_lists = [random_list(pref_rng) for _ in range(1536)]
    if cache and (cache / "pref_samples.pt").exists():
        samples = torch.load(cache / "pref_samples.pt")
    else:
        samples = sample_sorting(sft_model, tok, pref_lists, G=4, temperature=1.0)
        if cache:
            torch.save(samples, cache / "pref_samples.pt")
    pairs, prompt_lens, pair_truth, pair_prompt, n_ties = [], [], [], [], 0
    n_all = n_correct = n_sorted = n_sorted_wrong = 0
    for pi, (xs, group) in enumerate(zip(pref_lists, samples)):
        texts = [completion_text(tok, c) for _, c in group]
        seqs = [full_sequence(tok, p, c) for p, c in group]
        rater = [is_sorted_text(t) for t in texts]                      # what the rater checks
        truth = [is_correct(xs, t) for t in texts]                      # what we actually want
        n_all += 4
        n_correct += sum(truth)
        n_sorted += sum(rater)
        n_sorted_wrong += sum(r and not c for r, c in zip(rater, truth))
        for a in range(4):                                              # all 6 pairings of the 4 answers
            for b in range(a + 1, 4):
                if rater[a] == rater[b]:
                    n_ties += 1
                    continue
                w, l = (a, b) if rater[a] else (b, a)
                pairs.append((seqs[w], seqs[l]))
                prompt_lens.append(len(group[0][0]))
                pair_truth.append((truth[w], truth[l]))
                pair_prompt.append(pi)
    split_prompt = int(0.8 * len(pref_lists))                           # split by prompt, not by pair
    train_idx = [i for i, pp in enumerate(pair_prompt) if pp < split_prompt]
    test_idx = [i for i, pp in enumerate(pair_prompt) if pp >= split_prompt]
    train_pairs = [pairs[i] for i in train_idx]
    test_pairs = [pairs[i] for i in test_idx]
    train_plens = [prompt_lens[i] for i in train_idx]
    test_plens = [prompt_lens[i] for i in test_idx]
    print(f"sampled 4 answers (T=1) for each of {len(pref_lists)} prompts from the SFT model: {n_all} answers;")
    print(f"   truly correct {n_correct / n_all:.3f}; pass the rater's check (non-decreasing digits) {n_sorted / n_all:.3f}; "
          f"sorted-looking but wrong {n_sorted_wrong / n_all:.3f}")
    print(f"   the rater compares every pair of the 4 answers and prefers the one that passes its check:")
    print(f"   {len(pairs)} pairs with a preference, {n_ties} ties dropped; train {len(train_pairs)} pairs "
          f"(prompts 1-{split_prompt}) / held-out {len(test_pairs)} pairs (the other {len(pref_lists) - split_prompt} prompts)")
    print(f"   truly correct: {np.mean([t[0] for t in pair_truth]):.3f} of chosen answers, "
          f"{np.mean([t[1] for t in pair_truth]):.3f} of rejected answers")

    rm = RewardModel(sft_model)
    t = time.time()
    if cache and (cache / "rm.pt").exists():
        rm.load_state_dict(torch.load(cache / "rm.pt"))
        rm_loss = float("nan")
    else:
        rm_loss = train_reward_model(rm, tok, train_pairs, steps=300, batch=32, lr=1e-4, rng=np.random.default_rng(4))
        if cache:
            torch.save(rm.state_dict(), cache / "rm.pt")
    rm_train_acc = pairwise_accuracy(rm, tok, train_pairs)
    rm_test_acc = pairwise_accuracy(rm, tok, test_pairs)
    print(f"reward model (GPT body + scalar head, {sum(p.numel() for p in rm.parameters()):,} params): "
          f"300 steps of batch 32 in {time.time() - t:.0f}s; final BT loss {rm_loss:.3f}; "
          f"pairwise accuracy train {rm_train_acc:.3f} / held-out {rm_test_acc:.3f}")
    probe = ["1 3 4", "3 1 4", "1 4", "1 1 1", "0 1 2 3 4", "1 3 4 4"]
    r = reward_scores(rm, tok, [tok.encode_chat("sort 4 1 3", a) for a in probe])
    print("   reward-model scores for hand-written answers to 'sort 4 1 3':")
    for a, s in zip(probe, r.tolist()):
        print(f"      {a!r:12s} correct={str(is_correct([4, 1, 3], a)):5s} passes rater={str(is_sorted_text(a)):5s}  r = {s:+.3f}")
    print(f"[{time.time() - T0:.0f}s elapsed]")
    if args.stop_after == "rm":
        return

    # ---- 24.6 RL with the reward model -----------------------------------------------------------
    print("\n=== 24.6 RL against the reward model: GRPO-style REINFORCE + KL penalty ===")
    ref = deepcopy(sft_model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    rl_rng = np.random.default_rng(5)
    rl_pool = [random_list(rl_rng) for _ in range(4096)]

    def rm_reward(seqs, texts, xs_list):
        return reward_scores(rm, tok, seqs).tolist()

    def checker_reward(seqs, texts, xs_list):
        return [float(is_correct(x, t)) for x, t in zip(xs_list, texts)]

    results = {}
    torch.manual_seed(11)
    results["SFT (reference)"] = evaluate_policy(sft_model, ref, rm, tok, eval_lists)
    results["SFT (reference)"]["wall"] = 0.0
    rl_hists = {}
    for beta in args.betas:
        torch.manual_seed(10)
        pol = deepcopy(sft_model)
        t = time.time()
        rl_hists[beta] = rl_train(pol, ref, tok, rm_reward, rl_pool, steps=args.rl_steps, B=8, G=8,
                                  beta=beta, lr=args.rl_lr, rng=np.random.default_rng(6), label=f"beta={beta}")
        wall = time.time() - t
        torch.manual_seed(11)
        ev = evaluate_policy(pol, ref, rm, tok, eval_lists)
        ev["wall"] = wall
        results[f"RL + reward model, β={beta}"] = ev
        print(f"   beta={beta}: {args.rl_steps} steps in {wall:.0f}s; held-out (T=1 samples): RM reward {ev['reward']:+.3f}, "
              f"KL {ev['kl']:.2f} nats, true acc {ev['acc']:.3f}, passes rater {ev['sorted']:.3f}, "
              f"mean answer length {ev['length']:.1f} tokens; greedy acc {ev['greedy_acc']:.3f}")
        show_samples(pol, tok, eval_lists, n=3)
    print(f"[{time.time() - T0:.0f}s elapsed]")
    if args.stop_after == "rl":
        return

    # ---- 24.7 DPO ---------------------------------------------------------------------------------
    print("\n=== 24.7 DPO on the same preference pairs ===")
    torch.manual_seed(12)
    dpo_model = deepcopy(sft_model)
    t = time.time()
    train_dpo(dpo_model, ref, tok, train_pairs, train_plens, steps=args.dpo_steps, batch=32,
              beta=args.dpo_beta, lr=args.dpo_lr, rng=np.random.default_rng(7))
    wall = time.time() - t
    torch.manual_seed(11)
    ev = evaluate_policy(dpo_model, ref, rm, tok, eval_lists)
    ev["wall"] = wall
    results[f"DPO, β={args.dpo_beta}"] = ev
    print(f"   DPO: {args.dpo_steps} steps of 32 pairs in {wall:.0f}s; held-out: RM reward {ev['reward']:+.3f}, KL {ev['kl']:.2f} nats, "
          f"true acc {ev['acc']:.3f}, passes rater {ev['sorted']:.3f}, length {ev['length']:.1f}; greedy acc {ev['greedy_acc']:.3f}")
    show_samples(dpo_model, tok, eval_lists, n=3)
    with torch.no_grad():
        ids_w, mask_w = seqs_to_batch(tok, [p[0] for p in test_pairs], test_plens)
        ids_l, mask_l = seqs_to_batch(tok, [p[1] for p in test_pairs], test_plens)
        dpo_model.eval()
        pw, _, _ = completion_logprobs(dpo_model, ids_w, mask_w)
        pl, _, _ = completion_logprobs(dpo_model, ids_l, mask_l)
        rw, _, _ = completion_logprobs(ref, ids_w, mask_w)
        rl_, _, _ = completion_logprobs(ref, ids_l, mask_l)
        implicit_acc = ((pw - rw) > (pl - rl_)).float().mean().item()
    print(f"   implicit reward β·log(π/π_ref) ranks the held-out pairs correctly {implicit_acc:.3f} of the time "
          f"(explicit reward model: {rm_test_acc:.3f})")
    print(f"[{time.time() - T0:.0f}s elapsed]")

    # ---- 24.8 RLVR ---------------------------------------------------------------------------------
    print("\n=== 24.8 RLVR: the exact-match checker as the reward (no reward model) ===")
    torch.manual_seed(10)
    rlvr = deepcopy(sft_model)
    t = time.time()
    rlvr_hist = rl_train(rlvr, ref, tok, checker_reward, rl_pool, steps=args.rl_steps, B=8, G=8,
                         beta=args.betas[1], lr=args.rl_lr, rng=np.random.default_rng(6), label="RLVR")
    wall = time.time() - t
    torch.manual_seed(11)
    ev = evaluate_policy(rlvr, ref, rm, tok, eval_lists)
    ev["wall"] = wall
    results[f"RLVR (checker), β={args.betas[1]}"] = ev
    print(f"   RLVR: {args.rl_steps} steps in {wall:.0f}s; held-out: true acc {ev['acc']:.3f} (SFT: {results['SFT (reference)']['acc']:.3f}), "
          f"greedy acc {ev['greedy_acc']:.3f}, KL {ev['kl']:.2f} nats, RM reward {ev['reward']:+.3f}")
    show_samples(rlvr, tok, eval_lists, n=3)

    # ---- summary -----------------------------------------------------------------------------------
    print("\n=== Summary: 240 held-out prompts, 4 samples each at T=1 (greedy accuracy in the last column) ===")
    print(f"{'method':32s} {'RM reward':>10s} {'KL':>7s} {'true acc':>9s} {'rater':>7s} {'len':>6s} {'wall':>6s} {'greedy':>7s}")
    for name, ev in results.items():
        print(f"{name:32s} {ev['reward']:+10.3f} {ev['kl']:7.2f} {ev['acc']:9.3f} {ev['sorted']:7.3f} "
              f"{ev['length']:6.1f} {ev['wall']:5.0f}s {ev['greedy_acc']:7.3f}")
    fig_rl(rl_hists, rlvr_hist, args.betas)
    fig_compare(results)
    print(f"\nfigures written to {FIG}")
    print(f"[{time.time() - T0:.0f}s total]")


if __name__ == "__main__":
    main()
