"""Tests for lesson 0 of "The Transformer, line by line" (the map and how to read).

They can fail. They prove that
- every listing in the lesson equals the source and lines 1-22 are all quoted;
- every transcript and every Python block's output in the lesson is what the code prints now;
- every hand computation in the lesson equals the model's tensors;
- every stated effect of removing an import line happens;
- the trace is complete, balanced and leaves the model untouched;
- the reader's done-when check accepts a correct ledger and refuses the lesson's batch;
- importing part0 writes nothing, and nothing can be written under runs/.
"""
from __future__ import annotations

import io
import math
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import part0  # noqa: E402

ROOT = common.ROOT
LESSON = part0.LESSON
TEXT = LESSON.read_text(encoding="utf-8")
LINES = TEXT.split("\n")
PYTHON = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else sys.executable


# ------------------------------------------------------------------ parsing the lesson
def fenced_blocks():
    """(marker line or '', language, block text, index of the opening fence)."""
    out, i = [], 0
    while i < len(LINES):
        if LINES[i].startswith("```") and LINES[i].strip() != "```":
            lang = LINES[i].strip()[3:]
            j = i + 1
            while LINES[j].strip() != "```":
                j += 1
            k = i - 1
            while k >= 0 and not LINES[k].strip():
                k -= 1
            marker = LINES[k].strip() if k >= 0 and LINES[k].strip().startswith("<!--") else ""
            out.append((marker, lang, "\n".join(LINES[i + 1:j]), i))
            i = j + 1
        else:
            i += 1
    return out


BLOCKS = fenced_blocks()
TRANSCRIPTS = [(m[len("<!-- part0:"):-len(" -->")], body) for m, lang, body, _ in BLOCKS
               if m.startswith("<!-- part0:") and lang == "text"]
_RENDERED: dict[str, str] = {}


def rendered(item: str) -> str:
    if item not in _RENDERED:
        _RENDERED[item] = part0.render(item)
    return _RENDERED[item]


def run_python(code: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([PYTHON, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout.rstrip("\n")


# ------------------------------------------------------------------ listings
def test_listings_equal_the_source():
    assert common.verify_listings(LESSON) == []


def test_owned_lines_1_to_22_are_all_quoted():
    listings = common.parse_listings(TEXT)
    covered = common.covered_lines([LESSON], part0.SRC)
    assert set(range(1, 23)) <= covered, sorted(set(range(1, 23)) - covered)
    assert all(b - a + 1 <= 6 for _, a, b, _ in listings), "a listing is longer than six lines"
    assert covered <= set(range(1, 23)), "lesson 0 quotes lines it does not own"


def test_owned_lines_are_the_docstring_and_the_imports():
    src = common.read_lines(part0.SRC)
    assert src[0] == '"""' and src[11] == '"""'
    assert {n: src[n - 1] for n in part0.IMPORT_LINES} == {
        14: "import copy", 15: "import math", 16: "from dataclasses import dataclass",
        18: "import torch", 19: "import torch.nn as nn", 20: "import torch.nn.functional as F"}
    assert [src[n - 1] for n in (13, 17, 21, 22)] == ["", "", "", ""]


# ------------------------------------------------------------------ transcripts in step
def test_lesson_quotes_transcripts():
    items = {item for item, _ in TRANSCRIPTS}
    assert items >= set(part0.ITEMS), sorted(set(part0.ITEMS) - items)


@pytest.mark.parametrize("n", range(len(TRANSCRIPTS)))
def test_transcript_is_what_the_script_prints(n):
    item, body = TRANSCRIPTS[n]
    if item == "pyout":
        pytest.skip("checked by test_python_blocks_run_as_written")
    assert body.strip("\n"), f"empty transcript for {item}"
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    common.assert_transcript_within(body, rendered(item), f"transcript {n} ({item}) against part0.py {item}")


def test_cli_prints_the_same_text(capsys):
    assert part0.main(["flow"]) == 0
    assert capsys.readouterr().out.rstrip("\n") == rendered("flow")


def test_python_blocks_run_as_written():
    """Every Python block that is not a listing is followed by its real output."""
    checked = 0
    for idx, (marker, lang, body, _) in enumerate(BLOCKS):
        if lang != "python" or marker.startswith("<!-- lbl:"):
            continue
        nxt = BLOCKS[idx + 1]
        assert nxt[0] == "<!-- part0:pyout -->" and nxt[1] == "text", f"no output block after:\n{body}"
        assert run_python(body) == nxt[2], f"output drifted for:\n{body}"
        checked += 1
    assert checked >= 6


# ------------------------------------------------------------------ hand computations
def test_letters_and_counts_done_by_hand():
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    L = part0.letter_values(src, tgt_in, model.cfg)
    assert L == {"B": 1, "S": 4, "T": 3, "D": 4, "H": 2, "Dk": 2, "V": 8}
    assert 4 / 2 == 2.0 and 4 // 2 == 2 and model.encoder.layers[0].self_attn.d_k == 2
    assert 512 // 8 == 64
    with torch.no_grad():
        emb = model.src_embed(src)
        attn = model.encoder.layers[0].self_attn
        q = attn._split(attn.w_q(model.pos_enc(emb)))
        logits = model(src, tgt_in)
    assert (emb.numel(), q.numel(), logits.numel()) == (1 * 4 * 4, 1 * 2 * 4 * 2, 1 * 3 * 8) == (16, 16, 24)
    assert tuple(logits[0].shape) == (3, 8) and tuple(logits[0, 2].shape) == (8,)
    assert f"{logits[0, 2, 5].item():.4f}" in rendered("letters")
    assert 2 * 8 * 7 * 10 == 1120            # check-yourself 4
    assert 8 * 4 + 8 == 40 == sum(p.numel() for p in torch.nn.Linear(4, 8).parameters())


def test_shifted_target_alignment():
    _, tgt_in, tgt_out = common.tiny_batch()
    target = tgt_out[0].tolist()
    assert target == [6, 7, 2]
    assert [1] + target[:-1] == tgt_in[0].tolist() == [1, 6, 7]
    assert list(zip(tgt_in[0].tolist(), target)) == [(1, 6), (6, 7), (7, 2)]
    assert len([1] + target) != tgt_in.size(1)


def test_follow_one_number_by_hand():
    model = common.tiny_model()
    src, _, _ = common.tiny_batch()
    assert src[0, 0].item() == 3 and math.sqrt(model.cfg.d_model) == 2.0
    w = model.src_embed.lut.weight.detach()[3]
    with torch.no_grad():
        got = model.src_embed(src)[0, 0]
    hand = [float(f"{v:.4f}") * 2.0 for v in w.tolist()]
    assert max(abs(h - g) for h, g in zip(hand, got.tolist())) < 2e-4
    assert torch.allclose(got, w * 2.0, atol=0.0)
    text = rendered("follow")
    assert "-0.2276 x 2.0 =  -0.4552" in text and "-0.4551" in text   # the rounding case the lesson explains


def test_linear_layer_entry_by_hand():
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 2)
    y = lin(torch.tensor([1.0, 2.0, 3.0]))
    w, b = lin.weight.detach(), lin.bias.detach()
    hand = w[0, 0] * 1 + w[0, 1] * 2 + w[0, 2] * 3 + b[0]
    assert abs(hand.item() - y[0].item()) < 1e-6
    assert f"{y[0].item():.4f}" == "-0.8219"
    assert abs((-0.0043 + 0.6194 - 1.4256) - (-0.8105)) < 1e-9 and abs(-0.8105 - 0.0114 + 0.8219) < 1e-9


def test_reading_aloud_examples():
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert (x @ x.transpose(0, 1))[0, 1].item() == 1 * 4 + 2 * 5 + 3 * 6 == 32
    assert x.transpose(0, 1).tolist() != x.view(3, 2).tolist()
    assert x.transpose(0, 1).shape == x.view(3, 2).shape
    y = torch.zeros(1, 3, 4)
    assert tuple(y[:, -1].shape) == (1, 4)
    assert tuple(y.transpose(1, 2).shape) == (1, 4, 3) and tuple(y.sum(dim=-1).shape) == (1, 3)
    assert torch.nn.functional.relu(torch.tensor([-3.0, 0.5])).tolist() == [0.0, 0.5]


def test_docstring_facts():
    import transformer
    doc = transformer.__doc__
    assert doc[0] == "\n" and len(doc.split("\n")) == 12
    assert "arXiv:1706.03762v7" in doc
    assert "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023" in common.read_lines("paper/attention_is_all_you_need.txt")[7]
    assert "Dk = d_k = D / H" in doc
    src = common.read_lines(part0.SRC)
    assert "self.d_k = d_model // n_heads" in src[86]          # line 87, as the lesson says


def test_paper_quotations_are_in_the_paper_text():
    paper = re.sub(r"\s+", " ", (ROOT / "paper/attention_is_all_you_need.txt").read_text(encoding="utf-8"))
    for quote in [
        "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely",
        "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder",
        "Here, the encoder maps an input sequence of symbol representations (x1 , ..., xn ) to a sequence of continuous representations z = (z1 , ..., zn ). Given z, the decoder then generates an output sequence (y1 , ..., ym ) of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.",
        "produce outputs of dimension dmodel = 512",
        "we employ h = 8 parallel attention layers, or heads",
        "dk = dv = dmodel /h = 64",
        "The Transformer - model architecture",
        "target vocabulary of about 37000 tokens",
    ]:
        assert quote in paper, quote
        assert quote in re.sub(r"\s+", " ", TEXT) or quote.startswith("target vocabulary"), quote


# ------------------------------------------------------------------ use sites
def test_use_sites_agree_with_an_independent_tokenizer_count():
    found = part0.use_sites()
    assert sorted(found["copy"]["copy.deepcopy"]) == [166, 202]
    assert found["F"] == {"F.relu": [123]}
    assert found["dataclass"] == {"dataclass": [26]}
    assert sorted(ln for v in found["math"].values() for ln in v) == [57, 222, 235]
    assert sum(len(v) for v in found["torch"].values()) == 28
    assert sum(len(v) for v in found["nn"].values()) == 31
    assert len(found["nn"]["nn.Module"]) == 10
    source = (ROOT / part0.SRC).read_text(encoding="utf-8")
    counts = {name: 0 for name in found}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.NAME and tok.string in counts and tok.start[0] not in part0.IMPORT_LINES:
            counts[tok.string] += 1
    assert counts == {name: sum(len(v) for v in found[name].values()) for name in found}
    src = common.read_lines(part0.SRC)
    assert "False" in src[36] and "FFN" in src[113]           # the text-search remark in the lesson


# ------------------------------------------------------------------ ablations
@pytest.mark.parametrize("line, stage, where, name", [
    (14, "2 build the model", 166, "copy"), (15, "2 build the model", 235, "math"),
    (16, "1 run the file", 26, "dataclass"), (18, "1 run the file", 355, "torch"),
    (19, "1 run the file", 75, "nn"), (20, "3 forward pass", 123, "F")])
def test_removing_an_import_line(line, stage, where, name):
    got_stage, msg, got_where = part0.run_without(line)
    assert (got_stage, got_where) == (stage, where)
    assert msg == f"NameError: name '{name}' is not defined"
    assert "transformer_variant" not in sys.modules


def test_removal_control_passes_and_matches_the_real_model():
    stage, msg, where = part0.run_without(None)
    assert stage == "all three stages pass" and msg == "logits shape (1, 3, 8)" and where is None


def test_mistakes_are_real():
    text = rendered("mistakes")
    for needle in ["ModuleNotFoundError: No module named 'dataclass'",
                   "NameError: name 'torch' is not defined", "NameError: name 'nn' is not defined",
                   "NameError: name 'sqrt' is not defined", "NameError: name 'math' is not defined",
                   "has no attribute 'Relu'", "has no attribute 'deep_copy'", "must be tuple of ints"]:
        assert needle in text, needle
    with pytest.raises(TypeError):
        torch.zeros(1, 4, 4).view(1, 4, 2, 4 / 2)


# ------------------------------------------------------------------ ownership map
def test_ownership_partitions_the_three_files():
    for rel, n in ((part0.SRC, 427), (part0.TRAIN, 118), (part0.NUMPY, 883)):
        owned = sorted(ln for a, b, _ in part0.OWNERSHIP[rel] for ln in range(a, b + 1))
        assert owned == list(range(1, n + 1))
    per = {}
    for a, b, k in part0.OWNERSHIP[part0.SRC]:
        per[k] = per.get(k, 0) + b - a + 1
    assert per == {0: 22, 1: 74, 2: 45, 3: 38, 4: 66, 5: 85, 6: 37, 7: 60} and sum(per.values()) == 427
    assert part0.owner_of(part0.SRC, 250) == 2


def test_component_table_line_ranges_point_at_the_named_code():
    src = common.read_lines(part0.SRC)
    for line, needle in [(27, "class TransformerConfig"), (214, "class Embeddings"),
                         (225, "class PositionalEncoding"), (249, "def make_pad_mask"),
                         (49, "def scaled_dot_product_attention"), (75, "class MultiHeadAttention"),
                         (113, "class PositionwiseFeedForward"), (129, "class SublayerConnection"),
                         (149, "class EncoderLayer"), (179, "class DecoderLayer"),
                         (268, "class Transformer"), (318, "def noam_lr"),
                         (336, "def label_smoothed_loss"), (356, "def greedy_decode"),
                         (412, "def count_parameters"), (274, "self.pos_enc ="),
                         (279, "self.generator ="), (309, "src_mask ="), (310, "tgt_mask ="),
                         (61, "most negative number"), (66, "Sec 6.3 mentions attention dropout"),
                         (120, "not in paper text"), (290, "Xavier"), (73, "Sec 3.2.2"),
                         (362, "memory = model.encode"), (367, "out[:, -1]")]:
        assert needle in src[line - 1], (line, needle, src[line - 1])


def test_sibling_links_use_the_exact_filenames():
    names = {f"00_transformer_line_by_line_{slug}.md" for slug in part0.LESSON_SLUGS.values()}
    linked = set(re.findall(r"\((00_transformer_line_by_line_[\w]+\.md)\)", TEXT))
    assert linked <= names, sorted(linked - names)
    assert linked == names - {LESSON.name}


# ------------------------------------------------------------------ trace
@pytest.fixture(scope="module")
def trace():
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    return model, src, tgt_in, part0.trace_forward(model, src, tgt_in)


def test_trace_counts_and_order(trace):
    _, _, _, rows = trace
    assert len(rows) == 78
    assert sum(r["kind"] == "module" for r in rows) == 57
    assert [r["name"] for r in rows[:6]] == ["model [Transformer]", "make_pad_mask", "make_tgt_mask",
                                              "make_pad_mask", "make_causal_mask", "encode"]
    names = [r["name"] for r in rows]
    assert names.index("encoder [Encoder]") < names.index("decode") < names.index("decoder [Decoder]")
    assert [i + 1 for i, n in enumerate(names) if n == "pos_enc [PositionalEncoding]"] == [9, 38]
    assert rows[-1]["name"] == "generator [Linear]" and rows[-1]["out"] == "(1, 3, 8)"
    assert rows[0]["in"] == "(1, 4), (1, 3)" and rows[0]["out"] == "(1, 3, 8)"
    assert all(r["out"] != "?" for r in rows)


def test_trace_rows_the_lesson_points_at(trace):
    _, _, _, rows = trace
    row = {i + 1: r for i, r in enumerate(rows)}
    assert row[35]["name"] == "decode" and row[35]["in"].startswith("(1, 3), (1, 4, 4)")
    assert [row[i]["name"].split(".")[-1].split(" ")[0] for i in range(16, 25)] == [
        "w_q", "_split", "w_k", "_split", "w_v", "_split", "scaled_dot_product_attention", "dropout", "w_o"]
    assert row[17]["in"] == "(1, 4, 4)" and row[17]["out"] == "(1, 2, 4, 2)"
    assert row[65]["name"] == "scaled_dot_product_attention"
    assert row[65]["out"] == "(1, 2, 3, 2), (1, 2, 3, 4)"
    assert [row[i]["out"] for i in (29, 30, 31)] == ["(1, 4, 8)", "(1, 4, 8)", "(1, 4, 4)"]
    for i in (10, 34, 77):
        assert row[i]["in"] == row[i]["out"]
    assert "Identity" in row[34]["name"] and "Identity" in row[77]["name"]
    assert row[42]["in"].endswith("fn") and row[56]["in"].endswith("fn")
    assert row[27]["in"].endswith("PositionwiseFeedForward") and row[70]["in"].endswith("PositionwiseFeedForward")
    assert "encoder.layers.0 " in row[12]["name"] and "decoder.layers.0 " in row[41]["name"]
    assert row[12]["depth"] == row[34]["depth"] and row[41]["depth"] == row[77]["depth"]
    assert 33 - 12 + 1 == 22 and 76 - 41 + 1 == 36 and 22 + 36 == 58 and 78 - 58 == 20


def test_trace_line_ranges_point_at_the_code(trace):
    _, _, _, rows = trace
    src = common.read_lines(part0.SRC)
    for r in rows:
        a, b = r["lines"]
        assert 1 <= a <= b <= 427
        first = src[a - 1]
        if r["kind"] == "function":
            assert ("def " + r["name"] in first) or (r["name"] == "lambda" and "lambda" in first), (r, first)
        elif a == b:
            attr = r["name"].split(" ")[0].split(".")[-1]
            assert re.search(rf"self\.{attr}\s*=", first), (r, first)
        else:
            assert "def forward" in first, (r, first)


def test_tracing_leaves_no_hooks_and_does_not_change_the_output(trace):
    model, src, tgt_in, _ = trace
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert sys.getprofile() is None or "part0" not in repr(sys.getprofile())
    with torch.no_grad():
        again = model(src, tgt_in)
    fresh = common.tiny_model()
    with torch.no_grad():
        assert torch.equal(again, fresh(src, tgt_in))


def test_experiment_counts_follow_the_stated_rule():
    for n in (1, 2, 3, 6):
        for seed in ((0, 1, 2) if n < 6 else (0,)):
            m, f = part0.count_calls(n, seed)
            assert m + f == 20 + 58 * n
            assert (m, f) == (14 + 43 * n, 6 + 15 * n)
    assert part0.count_calls(6, 0) == (272, 96)
    assert "range across seeds, at every n_layers: 0 calls" in rendered("experiment")


# ------------------------------------------------------------------ ledger and done-when
def test_ledger_letters_equal_real_shapes():
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    rows = {name: (letters, tuple(t.shape)) for name, _, _, letters, t in part0.ledger(model, src, tgt_in)}
    assert rows["cross_attn_weights"] == ("B, H, T, S", (1, 2, 3, 4))
    assert rows["src_mask"] == ("B, 1, 1, S", (1, 1, 1, 4))
    assert rows["tgt_mask"] == ("B, 1, T, T", (1, 1, 3, 3))
    assert rows["logits"] == ("B, T, V", (1, 3, 8))
    assert "asserted" in rendered("flow")


GOOD = """src: 3 5 4 6 0
tgt_in: 1 6          # my own batch: S = 5, T = 2; D = 4
src_mask: 1 1 1 5
tgt_mask: 1 1 2 2
src_embedded: 1 5 4
memory: 1 5 4
q_split: 1 2 5 2
self_attn_weights: 1 2 2 2
cross_attn_weights: 1 2 2 5
decoder_out: 1 2 4
logits: 1 2 8
"""


def test_done_when_accepts_a_correct_ledger(tmp_path):
    f = tmp_path / "ledger.txt"
    f.write_text(GOOD)
    ok, text = part0.check_ledger(f)
    assert ok, text
    assert part0.main(["check-ledger", str(f)]) == 0


def test_done_when_fails_on_a_fresh_clone_and_on_wrong_shapes(tmp_path):
    assert part0.check_ledger(tmp_path / "missing.txt")[0] is False
    assert part0.main(["check-ledger", str(tmp_path / "missing.txt")]) == 1
    f = tmp_path / "ledger.txt"
    f.write_text(GOOD.replace("cross_attn_weights: 1 2 2 5", "cross_attn_weights: 1 2 5 2"))
    ok, text = part0.check_ledger(f)
    assert not ok and "FAIL  cross_attn_weights" in text and "(1, 2, 2, 5)" not in text
    f.write_text(GOOD.replace("logits: 1 2 8\n", ""))
    assert not part0.check_ledger(f)[0]


def test_done_when_refuses_target_feature_axis_ambiguity(tmp_path):
    """Correct tensor shapes do not suffice when T and D cannot be distinguished."""
    f = tmp_path / "ledger.txt"
    f.write_text("src: 3 5 4 6 0\ntgt_in: 1 6 7 5\n"
                 "src_mask: 1 1 1 5\ntgt_mask: 1 1 4 4\n"
                 "src_embedded: 1 5 4\nmemory: 1 5 4\nq_split: 1 2 5 2\n"
                 "self_attn_weights: 1 2 4 4\ncross_attn_weights: 1 2 4 5\n"
                 "decoder_out: 1 4 4\nlogits: 1 4 8\n")
    ok, text = part0.check_ledger(f)
    assert not ok and "T different from D = 4" in text
    assert part0.main(["check-ledger", str(f)]) == 1


@pytest.mark.parametrize("S,T,expected", [(16, 2, True), (5, 16, True),
                                          (17, 2, False), (5, 17, False)])
def test_done_when_position_limit_on_both_sequences(tmp_path, S, T, expected):
    f = tmp_path / "ledger.txt"
    # Shapes predicted from the lesson's letters, independently of part0.ledger.
    f.write_text("src: " + " ".join(["3"] * S) + "\ntgt_in: "
                 + " ".join(["1"] + ["6"] * (T - 1)) + "\n"
                 + f"src_mask: 1 1 1 {S}\ntgt_mask: 1 1 {T} {T}\n"
                 + f"src_embedded: 1 {S} 4\nmemory: 1 {S} 4\nq_split: 1 2 {S} 2\n"
                 + f"self_attn_weights: 1 2 {T} {T}\ncross_attn_weights: 1 2 {T} {S}\n"
                 + f"decoder_out: 1 {T} 4\nlogits: 1 {T} 8\n")
    ok, text = part0.check_ledger(f)
    assert ok is expected, text
    if not expected:
        assert "at most 16 positions" in text


def test_done_when_refuses_the_lessons_batch(tmp_path):
    f = tmp_path / "ledger.txt"
    f.write_text("src: 3 5 4 0\ntgt_in: 1 6 7\nsrc_mask: 1 1 1 4\ntgt_mask: 1 1 3 3\nsrc_embedded: 1 4 4\n"
                 "memory: 1 4 4\nq_split: 1 2 4 2\nself_attn_weights: 1 2 3 3\n"
                 "cross_attn_weights: 1 2 3 4\ndecoder_out: 1 3 4\nlogits: 1 3 8\n")
    ok, text = part0.check_ledger(f)
    assert not ok and "Use your own batch" in text
    reference = ROOT / "runs/transformer_lbl_20261208/part0/ledger_lesson_batch.txt"
    if reference.exists():
        assert part0.check_ledger(reference)[0] is False


# ------------------------------------------------------------------ writes nothing
def test_refuses_to_write_under_runs(tmp_path):
    for argv in (["experiment", "--out", "runs/transformer_lbl_20261208/part0/x.txt"],
                 ["figure", "--out", "runs/x.png"]):
        with pytest.raises(SystemExit) as err:
            part0.main(argv)
        assert "refusing to write under runs/" in str(err.value)
    assert not (ROOT / "runs/x.png").exists()


def test_importing_writes_nothing(tmp_path):
    figure = ROOT / "tutorial/figures/tlbl0_dataflow.png"
    before = figure.stat().st_mtime_ns if figure.exists() else None
    work = ROOT / "work/day0/transformer_lbl"
    had_work = work.exists()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4"}
    code = f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import part0; print(len(part0.ITEMS))"
    r = subprocess.run([PYTHON, "-c", code], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert list(tmp_path.iterdir()) == []
    assert (figure.stat().st_mtime_ns if figure.exists() else None) == before
    assert work.exists() == had_work


def test_figure_is_deterministic_and_referenced(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    part0.draw_figure(a)
    part0.draw_figure(b)
    assert a.read_bytes() == b.read_bytes() and a.stat().st_size > 10_000
    assert "](figures/tlbl0_dataflow.png)" in TEXT
    assert (ROOT / "tutorial/figures/tlbl0_dataflow.png").exists()


# ------------------------------------------------------------------ the researcher thread
def test_thread_audit_scores_100():
    sys.path.insert(0, str(ROOT / "code" / "research"))
    import thread_audit
    result = thread_audit.score_file(LESSON)
    assert result["status"] == "five-block"
    assert result["score"] == 100, result["missing"]


def test_no_forbidden_wording():
    low = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator", "another job", "when available"]:
        assert not re.search(r"\b" + phrase + r"\b", low), phrase


def test_glossary_rows_name_a_lesson():
    start = TEXT.index("## T0.10 Glossary")
    end = TEXT.index("## T0.11")
    rows = [l for l in TEXT[start:end].split("\n") if l.startswith("| ") and not l.startswith("| Term") and not l.startswith("|---")]
    assert len(rows) >= 60
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 3 and cells[1].endswith("."), row
        assert all(0 <= int(k) <= 10 for k in cells[2].split(", ")), row
