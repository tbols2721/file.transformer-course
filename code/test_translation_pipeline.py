"""
test_translation_pipeline.py -- Tests for Chapter 23's translation pipeline
(code/wmt14/). No network: a tiny synthetic parallel corpus is built here.

Run:
    python -m pytest code/test_translation_pipeline.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "wmt14"))

from transformer import (Transformer, TransformerConfig, beam_search,  # noqa: E402
                         label_smoothed_loss, make_optimizer_and_scheduler)
from prepare_data import (BOS, EOS, PAD, UNK, bucket_batches, collate,  # noqa: E402
                          encode_split, fixed_size_batches, padding_waste,
                          pair_len, train_spm)
from train_translation import average_checkpoints, corpus_bleu, ids_to_text  # noqa: E402

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# A synthetic "parallel corpus": English-ish source, target = words reversed
# with a fixed word-to-word dictionary. Deterministic.
# ---------------------------------------------------------------------------
WORDS = ["cat", "dog", "house", "tree", "river", "small", "big", "red", "runs",
         "sleeps", "the", "a", "under", "over", "near", "old", "young", "happy"]
DICT = {w: w[::-1] + "e" for w in WORDS}   # 'cat' -> 'tace'


def synthetic_corpus(n=400, seed=0):
    rng = np.random.default_rng(seed)
    src, tgt = [], []
    for _ in range(n):
        k = int(rng.integers(3, 12))
        ws = [WORDS[i] for i in rng.integers(0, len(WORDS), k)]
        src.append(" ".join(ws) + ".")
        tgt.append(" ".join(DICT[w] for w in reversed(ws)) + ".")
    return src, tgt


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    src, tgt = synthetic_corpus()
    (d / "train.en").write_text("\n".join(src) + "\n")
    (d / "train.de").write_text("\n".join(tgt) + "\n")
    sp = train_spm([d / "train.en", d / "train.de"], d / "spm", vocab_size=120)
    return d, sp, src, tgt


# --- SentencePiece ----------------------------------------------------------
def test_spm_special_ids_match_transformer_py(corpus):
    _, sp, _, _ = corpus
    assert sp.pad_id() == PAD == 0 and sp.bos_id() == BOS == 1
    assert sp.eos_id() == EOS == 2 and sp.unk_id() == UNK == 3
    assert sp.get_piece_size() == 120


def test_spm_round_trip(corpus):
    _, sp, src, tgt = corpus
    for s in src[:50] + tgt[:50]:
        ids = sp.encode(s)
        assert all(i >= 4 for i in ids)            # no special ids inside text
        assert sp.decode(ids) == s                 # exact reconstruction
    # ids_to_text strips BOS/EOS/PAD and stops at EOS
    ids = sp.encode(src[0])
    assert ids_to_text(sp, [BOS] + ids + [EOS, PAD, PAD]) == src[0]
    assert ids_to_text(sp, [BOS] + ids[:3] + [EOS] + ids[3:]) == sp.decode(ids[:3])


def test_encode_split_length_filter(corpus):
    _, sp, src, tgt = corpus
    data, dropped = encode_split(sp, src, tgt, max_len=None)
    assert dropped == 0 and len(data["src"]) == len(src)
    data10, dropped10 = encode_split(sp, src, tgt, max_len=10)
    assert dropped10 > 0 and len(data10["src"]) + dropped10 == len(src)
    assert all(len(s) <= 10 and len(t) <= 10 for s, t in zip(data10["src"], data10["tgt"]))


# --- Batching ---------------------------------------------------------------
def test_bucketed_batches_respect_budget_and_cover_everything(corpus):
    _, sp, src, tgt = corpus
    data, _ = encode_split(sp, src, tgt, max_len=40)
    budget = 200
    batches = bucket_batches(data["src"], data["tgt"], budget, np.random.default_rng(1))
    seen = sorted(i for b in batches for i in b)
    assert seen == list(range(len(data["src"])))           # every pair exactly once
    for b in batches:
        L = max(pair_len(data["src"][i], data["tgt"][i]) for i in b)
        assert len(b) * L <= budget                           # token budget
        assert all(len(data["src"][i]) <= 40 and len(data["tgt"][i]) <= 40 for i in b)
        s, ti, to = collate(data["src"], data["tgt"], b)
        assert s.shape[0] == ti.shape[0] == to.shape[0] == len(b)
        assert s.shape[1] * len(b) <= budget and ti.shape[1] * len(b) <= budget
        assert (ti[:, 0] == BOS).all()                        # shifted right
        assert ((to == EOS).sum(1) == 1).all()                # exactly one EOS per row


def test_bucketed_batches_are_homogeneous(corpus):
    _, sp, src, tgt = corpus
    data, _ = encode_split(sp, src, tgt)
    bucketed = bucket_batches(data["src"], data["tgt"], 300)
    naive = fixed_size_batches(data["src"], data["tgt"], 16)
    w_b, _, _ = padding_waste(data["src"], data["tgt"], bucketed)
    w_n, _, _ = padding_waste(data["src"], data["tgt"], naive)
    assert w_b < w_n


def test_bucket_batches_chapter_23_worked_example():
    # Chapter 23.5: padded widths [7, 8, 8, 9, 15, 16], budget 32 -> three
    # batches costing 24, 30 and 16 cells (70 cells for 63 real ones).
    widths = [7, 8, 8, 9, 15, 16]
    src = [[5] * (w - 1) for w in widths]
    tgt = [[5] * (w - 1) for w in widths]          # pair_len = len(tgt) + 1 = w
    batches = bucket_batches(src, tgt, 32, np.random.default_rng(0))
    groups = sorted(sorted(widths[i] for i in b) for b in batches)
    assert groups == [[7, 8, 8], [9, 15], [16]]
    assert sorted(len(g) * max(g) for g in groups) == [16, 24, 30]


def test_evaluate_loss_uses_the_requested_smoothing():
    from train_translation import evaluate_loss
    torch.manual_seed(0)
    cfg = TransformerConfig(src_vocab=12, tgt_vocab=12, d_model=16, n_layers=1,
                            n_heads=2, d_ff=32, dropout=0.0, max_len=16)
    model = Transformer(cfg)
    data = {"src": [[4, 5, 6], [7, 8], [9, 10, 11, 4]],
            "tgt": [[6, 5, 4], [8, 7], [4, 11, 10, 9]]}
    ls0, nll0 = evaluate_loss(model, data, "cpu", eps=0.0)
    ls1, nll1 = evaluate_loss(model, data, "cpu", eps=0.1)
    assert abs(ls0 - nll0) < 1e-5          # eps = 0: smoothed loss is the NLL
    assert abs(nll0 - nll1) < 1e-6 and abs(ls1 - ls0) > 1e-3


def test_padding_waste_by_hand():
    src = [[5], [5], [5, 6, 7], [5, 6, 7]]
    tgt = [[8], [8], [8, 9, 10], [8, 9, 10]]
    # one batch of all four: S = 3, T = 4 -> 4 * 7 = 28 cells; real = 2*(1+2) + 2*(3+4) = 20
    w, real, padded = padding_waste(src, tgt, [[0, 1, 2, 3]])
    assert (real, padded) == (20, 28) and abs(w - 8 / 28) < 1e-12
    # bucketed into {0,1} and {2,3}: no padding at all
    w2, _, _ = padding_waste(src, tgt, [[0, 1], [2, 3]])
    assert w2 == 0.0


# --- Checkpoint averaging ---------------------------------------------------
def test_average_checkpoints_is_the_mean(tmp_path):
    cfg = TransformerConfig(src_vocab=20, tgt_vocab=20, d_model=16, n_layers=1,
                            n_heads=2, d_ff=32, max_len=16)
    a, b = Transformer(cfg), Transformer(cfg)
    torch.save({"model": a.state_dict()}, tmp_path / "a.pt")
    torch.save({"model": b.state_dict()}, tmp_path / "b.pt")
    avg = average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"])
    for k, v in a.state_dict().items():
        expected = (v.float() + b.state_dict()[k].float()) / 2
        assert torch.allclose(avg[k], expected, atol=1e-7), k
    m = Transformer(cfg)
    m.load_state_dict(avg)          # loads into a model with tied embeddings
    assert torch.equal(m.generator.weight, m.src_embed.lut.weight)


# --- Beam search on a toy copy task -----------------------------------------
def test_beam_search_ends_with_eos_after_short_training():
    torch.manual_seed(0)
    V, L = 12, 5                   # ids 4..11 are "words"; copy sequences of length 2..L
    cfg = TransformerConfig(src_vocab=V, tgt_vocab=V, d_model=32, n_layers=1,
                            n_heads=2, d_ff=64, dropout=0.0, max_len=32)
    model = Transformer(cfg)
    opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, warmup=10, factor=0.5)

    def batch(n):
        src, tgt = [], []
        for _ in range(n):
            k = int(torch.randint(2, L + 1, (1,)))
            s = torch.randint(4, V, (k,)).tolist()
            src.append(s); tgt.append(s)
        return src, tgt

    for _ in range(50):
        src, tgt = batch(64)
        s, ti, to = collate(src, tgt, list(range(64)))
        loss = label_smoothed_loss(model(s, ti), to, 0.1, PAD)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    src = torch.tensor([[4, 7, 9]])
    out = beam_search(model, src, max_len=3 + 50, bos_idx=BOS, eos_idx=EOS, beam_size=4, alpha=0.6)
    assert out[0].item() == BOS
    assert out[-1].item() == EOS
    assert len(out) <= 3 + 50


# --- sacrebleu --------------------------------------------------------------
def test_sacrebleu_identical_is_100():
    refs = ["Ein Mann fährt ein Fahrrad.", "Zwei Hunde spielen im Park."]
    assert abs(corpus_bleu(refs, refs) - 100.0) < 1e-9
    assert corpus_bleu(["Ein Mann", "Zwei Hunde"], refs) < 100.0


def test_translation_resume_preserves_dropout_and_batch_position(tmp_path, monkeypatch):
    import train_translation as trainer
    data = tmp_path / 'data'; data.mkdir()
    pairs = {'src': [[4, 5 + i % 3, 6] for i in range(30)],
             'tgt': [[6, 5 + i % 3, 4] for i in range(30)]}
    torch.save(pairs, data / 'train.pt'); torch.save(pairs, data / 'valid.pt')
    class Tokenizer:
        def get_piece_size(self): return 10
    monkeypatch.setattr(trainer, 'load_spm', lambda _: Tokenizer())
    monkeypatch.setattr(trainer, 'read_lines', lambda _: ['x'] * 30)
    monkeypatch.setattr(trainer, 'evaluate_loss', lambda *a, **k: (1., 1.))
    monkeypatch.setattr(trainer, 'evaluate_bleu', lambda *a, **k: (0., []))
    common = ['--data', str(data), '--d_model', '16', '--n_layers', '1', '--n_heads', '2',
              '--d_ff', '32', '--max_tokens', '16', '--warmup', '2', '--eval_every', '2',
              '--ckpt_every', '2']
    full, split = tmp_path / 'full', tmp_path / 'split'
    trainer.main(common + ['--out', str(full), '--steps', '4'])
    trainer.main(common + ['--out', str(split), '--steps', '2'])
    trainer.main(common + ['--out', str(split), '--steps', '4', '--resume', str(split / 'last.pt')])
    a, b = (trainer.load_checkpoint(p / 'last.pt') for p in [full, split])
    for key in a['model']: assert torch.equal(a['model'][key], b['model'][key])
    for i, state in a['opt']['state'].items():
        for key, value in state.items(): assert torch.equal(value, b['opt']['state'][i][key])
    assert torch.equal(a['rng_cpu'], b['rng_cpu'])
    assert a['loop_state'] == b['loop_state']
