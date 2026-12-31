"""Tests for code/19_moe_rag_agents.py (Chapter 35). Run: pytest code/test_moe_rag_agents.py -q
Everything here is small, CPU-only and needs no downloads (the dense retriever is exercised with a
deterministic hashed bag-of-words embedder, not MiniLM)."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "lab_gpt"))
M = importlib.import_module("19_moe_rag_agents")
from my_gpt import SwiGLU  # noqa: E402

torch.manual_seed(0)


# ---------------------------------------------------------------- MoE ------
def test_moe_with_one_expert_equals_dense():
    """E=1, top-1: the router's softmax is identically 1, so MoEFFN(x) == SwiGLU(x)."""
    torch.manual_seed(0)
    dense = SwiGLU(16, 40)
    moe = M.MoEFFN(16, 40, n_experts=1, top_k=1)
    moe.experts[0].load_state_dict(dense.state_dict())
    x = torch.randn(2, 5, 16)
    assert torch.allclose(moe(x), dense(x), atol=1e-6)
    assert torch.allclose(moe.last_fraction, torch.tensor([1.0]))


def test_topk_routing_selects_k_experts_and_weights_sum_to_one():
    torch.manual_seed(0)
    for k in (1, 2, 3):
        moe = M.MoEFFN(8, 16, n_experts=4, top_k=k)
        h = torch.randn(50, 8)
        logits, probs, idx, w = moe.route(h)
        assert idx.shape == (50, k) and w.shape == (50, k)
        # the chosen experts are distinct and are the k largest logits
        for i in range(50):
            assert len(set(idx[i].tolist())) == k
            assert set(idx[i].tolist()) == set(logits[i].topk(k).indices.tolist())
        if k == 1:
            assert torch.allclose(w[:, 0], probs.max(-1).values)          # Switch: gate = p_{i*} < 1
        else:
            assert torch.allclose(w.sum(-1), torch.ones(50), atol=1e-6)  # Mixtral: softmax over top-k
        # forward: every token touches exactly k expert slots
        out = moe(h.view(2, 25, 8))
        assert out.shape == (2, 25, 8)
        assert abs(moe.last_fraction.sum().item() - 1.0) < 1e-6


def test_balance_loss_is_one_under_uniform_routing_and_larger_when_collapsed():
    """Switch eq. 4-6 with alpha=1: value exactly 1 when f and P are uniform; N*max(p) >= 1 when one
    expert takes everything; and >= 1 for confident routers (p ~ one-hot) because then
    N * sum f_i^2 = 1 + N * ||f - 1/N||^2."""
    E = 4
    uniform = torch.zeros(64, E)                                      # equal logits -> P uniform
    uniform[torch.arange(64), torch.arange(64) % E] = 1e-3            # tiny tie-breakers -> f uniform
    assert abs(M.balance_loss(uniform, alpha=1.0).item() - 1.0) < 1e-3
    collapsed = torch.zeros(64, E)
    collapsed[:, 2] = 8.0                                             # everything to expert 2
    assert M.balance_loss(collapsed, alpha=1.0).item() > 1.0 + 1e-3
    assert abs(M.balance_loss(collapsed, alpha=1.0).item() - E * F.softmax(collapsed[0], -1).max().item()) < 1e-5
    torch.manual_seed(1)
    for _ in range(20):                                               # confident random routers
        logits = 10 * torch.randn(128, E)
        assert M.balance_loss(logits, alpha=1.0).item() >= 1.0 - 1e-4
    # the loss is minimised by uniform routing: gradient wrt P vanishes (up to the softmax) there
    assert M.balance_loss(uniform, alpha=0.01).item() == pytest.approx(0.01, abs=1e-5)


def test_upcycled_moe_equals_dense_before_noise():
    torch.manual_seed(0)
    dense = M.make_model(vocab_size=30)
    up = M.upcycle(dense, E=4, k=2, noise_std=0.0)
    x = torch.randint(0, 30, (2, 12))
    with torch.no_grad():
        assert torch.allclose(up(x), dense(x), atol=1e-5)
    # and the parameter accounting: 4 copies of each FFN plus a router per layer
    per_ffn = sum(p.numel() for p in dense.blocks[0].ffn.parameters())
    assert M.count_params(up) == M.count_params(dense) + 4 * (3 * per_ffn + 128 * 4)
    assert M.count_params(up, active=True) == M.count_params(dense) + 4 * (per_ffn + 128 * 4)


def test_lm_windows_use_the_recorded_range():
    # Chapter 35's MoE, upcycling and Do-block numbers were recorded with starts drawn from 0..N-T-2.
    # A seeded draw must match that formula exactly; lab GPT's sampler v2 (0..N-T-1) changes every
    # batch, and with it every number in sections 35.4 and 35.6.
    import train_gpt
    data = torch.arange(1000)
    T, B = 64, 32
    x, y = M.get_batch(data, T, B, generator=torch.Generator().manual_seed(0))
    starts = torch.randint(len(data) - T - 1, (B,), generator=torch.Generator().manual_seed(0))
    assert torch.equal(x[:, 0], starts) and torch.equal(y, x + 1) and x.shape == (B, T)
    xv, _ = train_gpt.get_batch(data, T, B, generator=torch.Generator().manual_seed(0))
    assert not torch.equal(x, xv)                                     # the v2 sampler draws other windows
    assert M.train_lm.__globals__["get_batch"] is M.get_batch         # train_lm/estimate_loss use this copy


def test_capacity_factor_drops_tokens():
    torch.manual_seed(0)
    moe = M.MoEFFN(8, 16, n_experts=2, top_k=1, capacity_factor=0.5)
    h = torch.randn(1, 40, 8)
    moe(h)
    assert moe.last_dropped > 0          # at most 10 of 40 tokens per expert -> at least half dropped


# ---------------------------------------------------------- retrieval ------
def hashed_bow(texts, dim=256):
    """Deterministic bag-of-words embedding (feature hashing), L2-normalised: cosine = word overlap."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in M.tokenize_bm25(t):
            out[i, hash(w) % dim] += 1.0
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


CORPUS = [
    "the quick brown fox jumps over the lazy dog near the river bank",
    "stochastic gradient descent updates parameters with noisy gradient estimates each step",
    "rotary position embeddings rotate query and key vectors by an angle proportional to position",
    "a mixture of experts layer routes each token to a few expert feed-forward networks",
    "beam search keeps the k best partial hypotheses at every decoding step",
]


def test_bm25_and_cosine_return_the_planted_passage_first():
    ret = M.Retriever(CORPUS, [f"doc{i}" for i in range(len(CORPUS))], embed_fn=hashed_bow)
    q = "which passage is about rotary position embeddings of queries and keys?"
    assert ret.sparse(q, 1)[0][0] == 2
    assert ret.dense(q, 1)[0][0] == 2
    assert ret.hybrid(q, 1)[0][0] == 2
    q2 = "routing tokens to expert networks in a mixture of experts"
    assert ret.sparse(q2, 1)[0][0] == 3 and ret.dense(q2, 1)[0][0] == 3
    # BM25 sanity: a term that appears in every document carries ~no weight
    assert ret.bm25.idf["the"] < ret.bm25.idf["rotary"]


def test_chunking_covers_the_text_with_overlap():
    words = [f"w{i}" for i in range(500)]
    chunks = M.chunk_words(" ".join(words), size=100, overlap=20)
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == "w499"
    assert chunks[1].split()[0] == "w80"                              # stride = size - overlap
    assert all(len(c.split()) <= 100 for c in chunks)


# ---------------------------------------------------------------- ReAct ----
def test_calculator_is_safe_and_correct():
    assert M.calculator("6144 * 4") == "24576"
    assert M.calculator("(2 + 3) ** 2 / 5") == "5"
    assert M.calculator("__import__('os').system('ls')").startswith("error")


def test_react_loop_terminates_and_calls_the_calculator():
    calls = []

    def calc(expr):
        calls.append(expr)
        return M.calculator(expr)

    tools = {"calculator": calc, "lookup": lambda q: "PaLM was trained on 6144 TPU v4 chips."}
    model = M.ScriptedLLM([
        "Thought: look it up.\nAction: lookup[PaLM chips]",
        "Thought: multiply.\nAction: calculator[6144 * 4]",
        "Thought: done.\nAction: finish[24576]",
    ])
    answer, n_steps, transcript = M.react("How many chips times 4?", model, tools, max_steps=6, log=lambda *_: None)
    assert answer == "24576" and n_steps == 3
    assert calls == ["6144 * 4"]
    assert "Observation: 24576" in transcript
    # a model that never finishes is cut off at max_steps and returns None
    looping = M.ScriptedLLM(["Thought: hmm.\nAction: calculator[1 + 1]"])
    answer, n_steps, _ = M.react("q", looping, tools, max_steps=4, log=lambda *_: None)
    assert answer is None and n_steps == 4


def test_majority_vote_and_number_extraction():
    assert M.majority_vote(["98", "97", "98", None]) == "98"
    assert M.extract_number("So the answer is 1,234.") == "1234"
    assert M.extract_number("5 + 6 = 11 pencils") == "11"


# ------------------------------------------------------- addition world ----
def test_scratchpad_and_reward():
    assert M.scratchpad(27, 55) == "7+5=12 2+5+1=8 = 82"
    assert M.final_answer("7+5=12 2+5+1=8 = 82") == "82" and M.final_answer("82") == "82"
    assert M.add_reward(27, 55, "7+5=12 2+5+1=8 = 82") == pytest.approx(1.1)
    assert M.add_reward(27, 55, "81") == pytest.approx(0.1)           # parsable but wrong
    assert M.add_reward(27, 55, "eighty") == 0.0


def test_mutual_knn_alignment_bounds():
    torch.manual_seed(0)
    a = torch.randn(200, 16)
    assert M.mutual_knn(a, a, k=10) == pytest.approx(1.0)              # identical kernels
    assert M.mutual_knn(a, 3 * a @ torch.linalg.qr(torch.randn(16, 16))[0], k=10) == pytest.approx(1.0)  # rotation+scale
    b = torch.randn(200, 16)
    assert M.mutual_knn(a, b, k=10) < 0.2                              # unrelated: near chance 10/199
