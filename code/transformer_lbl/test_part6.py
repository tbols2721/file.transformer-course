"""Tests for Part 6 of "The Transformer, line by line" (loss, schedule, one training step).

They can fail: the lesson's listings must equal the source files, every owned line must be
quoted, every transcript and every Python block in the lesson must still print what the lesson
shows, every hand computation must equal the model's tensors, and every ablation must have
the effect the lesson states.
"""
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import part6  # noqa: E402
from transformer import label_smoothed_loss, noam_lr  # noqa: E402

LESSON = part6.LESSON
TEXT = LESSON.read_text(encoding="utf-8") if LESSON.exists() else ""
EVIDENCE = common.ROOT / "runs" / "transformer_lbl_20261208" / "part6"
# Items whose printed numbers are losses along a training run. Each update feeds the rounding
# difference of the last one back in, so two machines drift apart: 300 updates on x86_64 end at
# 0.935, on aarch64 at 1.132. test_ablation_no_warmup_has_the_higher_loss_at_every_printed_step
# checks the effect itself on every machine.
TRAINING_ITEMS = {"no-warmup": "300 training updates amplify rounding differences, so the losses differ from the first decimal"}


def test_lesson_exists():
    assert LESSON.exists(), LESSON


def test_listings_match_the_source_files():
    assert common.verify_listings(LESSON) == []


@pytest.mark.parametrize("relpath", sorted(part6.OWNED))
def test_every_owned_line_is_quoted(relpath):
    first, last = part6.OWNED[relpath]
    covered = common.covered_lines([LESSON], relpath)
    missing = [n for n in range(first, last + 1) if n not in covered]
    assert missing == [], f"{relpath}: lines not quoted by the lesson: {missing}"


def test_listings_are_small():
    """A first-time listing is at most 7 lines; the one recap of a whole function is longer."""
    sizes = [(p, a, b) for p, a, b, _ in common.parse_listings(TEXT)]
    long = [(p, a, b) for p, a, b in sizes if b - a + 1 > 7]
    assert long == [("code/transformer.py", 336, 349)], long


@pytest.mark.parametrize("item", sorted(part6.ITEMS))
def test_cli_transcripts_are_in_step(item):
    runs = part6.lesson_runs(TEXT)
    assert item in runs, f"the lesson does not quote `part6.py {item}`"
    if item in TRAINING_ITEMS:
        common.skip_off_recorded_machine(f"the lesson's transcript of part6.py {item}", TRAINING_ITEMS[item])
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    common.assert_transcript(runs[item].rstrip(), part6.capture(part6.ITEMS[item]),
                             f"the lesson's transcript of part6.py {item}")


def test_every_python_block_has_an_output_and_an_id():
    blocks, outs = part6.lesson_snippets(TEXT), part6.lesson_outputs(TEXT)
    assert len(blocks) >= 20
    assert set(blocks) == set(outs)
    # every ```python fence is either a verified listing or a named block
    n_python = TEXT.count("```python\n")
    assert n_python == len(blocks) + len(common.parse_listings(TEXT))


@pytest.mark.parametrize("sid", sorted(part6.lesson_snippets(TEXT)))
def test_python_blocks_print_what_the_lesson_shows(sid):
    code = part6.lesson_snippets(TEXT)[sid]
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    # This block deliberately prints a float32 rounding residue at p=q. Use the
    # lesson's V=13 absolute tolerance across machines; keep all text checks.
    atol = 1e-6 if sid == "floor-rounding" else 0.0
    common.assert_transcript(part6.lesson_outputs(TEXT)[sid].rstrip(), part6.capture(part6.run_snippet, code),
                             f"the output the lesson shows for block {sid}", atol=atol)


def test_one_block_runs_as_a_separate_process():
    """`part6.py snippet ID` runs a block exactly as written, from the repository root."""
    out = subprocess.run([sys.executable, str(HERE / "part6.py"), "snippet", "softmax-by-hand"],
                         capture_output=True, text=True, cwd=common.ROOT, check=True).stdout
    assert out.rstrip() == part6.lesson_outputs(TEXT)["softmax-by-hand"].rstrip()


def test_evidence_blocks_equal_the_saved_runs():
    import re
    found = re.findall(r"<!-- evidence:(\S+) -->\n```text\n(.*?)\n```", TEXT, re.S)
    assert len(found) == 2
    for rel, body in found:
        assert (common.ROOT / rel).read_text(encoding="utf-8").rstrip() == body.rstrip(), rel


def test_training_run_matches_chapter_10_numbers():
    """The lesson says every loss / lr / exact-match value Chapter 10 shows is identical."""
    run = (EVIDENCE / "train_reverse_task_stdout.txt").read_text(encoding="utf-8")
    for line in ("step   250  loss 1.091  lr 3.92e-03  exact-match  45.7%",
                 "step  1000  loss 0.691  lr 3.95e-03  exact-match  94.5%",
                 "step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%",
                 "model: 234,304 parameters"):
        assert line in run
    ch10 = (common.ROOT / "tutorial" / "10_training_and_inference.md").read_text(encoding="utf-8")
    for line in ("step   250  loss 1.091  lr 3.92e-03  exact-match  45.7%  (4s)",
                 "step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%  (41s)"):
        assert line in ch10


# ----------------------------------------------------------------- hand computations
def test_softmax_and_log_softmax_by_hand_equal_torch():
    logits = part6.tiny_logits(double=True)
    for t in range(3):
        z = logits[0, t].tolist()
        assert part6.softmax_by_hand(z) == pytest.approx(logits[0, t].softmax(-1).tolist(), abs=1e-14)
        assert part6.log_softmax_by_hand(z) == pytest.approx(logits[0, t].log_softmax(-1).tolist(), abs=1e-14)
    assert part6.log_softmax_by_hand([1000.0, 0.0]) == [0.0, -1000.0]
    assert torch.tensor([1000.0, 0.0]).softmax(-1).log()[1].item() == -math.inf


def test_smoothed_loss_by_hand_equals_the_function():
    logits = part6.tiny_logits(double=True)
    _, _, tgt_out = common.tiny_batch()
    per_position = []
    for t, y in enumerate(tgt_out[0].tolist()):
        q = part6.smoothed_target(8, y)
        assert sum(q) == pytest.approx(1.0, abs=1e-15)
        assert q[y] == 0.9 and q[0] == pytest.approx(0.1 / 7)      # the pad column gets eps/(V-1)
        per_position.append(part6.cross_entropy_by_hand(q, part6.log_softmax_by_hand(logits[0, t].tolist())))
    assert sum(per_position) / 3 == pytest.approx(label_smoothed_loss(logits, tgt_out).item(), abs=1e-13)
    assert f"{per_position[0]:.6f}" == "2.000745"


def test_the_three_conventions():
    logits = part6.tiny_logits(double=True)
    _, _, tgt_out = common.tiny_batch()
    flat, tgt = logits.view(-1, 8), tgt_out.view(-1)
    ours = label_smoothed_loss(logits, tgt_out).item()
    builtin = F.cross_entropy(flat, tgt, label_smoothing=0.1, ignore_index=0).item()
    matched = F.cross_entropy(flat, tgt, label_smoothing=0.1 * 8 / 7, ignore_index=0).item()
    assert abs(ours - builtin) > 1e-3                       # same "0.1", different loss
    assert ours == pytest.approx(matched, abs=1e-13)        # equal after eps' = eps V / (V - 1)
    assert label_smoothed_loss(logits, tgt_out, eps=0.0).item() == pytest.approx(
        F.cross_entropy(flat, tgt, ignore_index=0).item(), abs=1e-13)
    assert part6.pytorch_smoothed_target(8, 6)[6] == pytest.approx(0.9125)
    assert part6.pytorch_smoothed_target(8, 6)[0] == pytest.approx(0.0125)


@pytest.mark.parametrize("V", [2, 8, 13, 37000])
def test_floor_is_the_minimum_and_is_reached_at_p_equal_q(V):
    floor = part6.smoothing_floor(V)
    y = 1
    q = torch.tensor(part6.smoothed_target(V, y), dtype=torch.float64)
    at_q = label_smoothed_loss(q.log().view(1, 1, V), torch.tensor([[y]])).item()
    # A float64 sum of V terms. On the recorded machine it is within 1e-12 of the closed form. Another
    # machine adds the terms in another order; the rounding-error bound for that is V * eps * |sum|
    # (3.7e-11 for V = 37000; the aarch64 DGX Spark differs by 1.7e-12 there).
    bound = 1e-12 if common.on_recorded_machine() else max(1e-12, V * torch.finfo(torch.float64).eps * abs(floor))
    assert at_q == pytest.approx(floor, abs=bound)
    torch.manual_seed(0)
    for _ in range(20):
        logits = torch.randn(1, 1, V, dtype=torch.float64) * 3
        assert label_smoothed_loss(logits, torch.tensor([[y]])).item() >= floor
    assert f"{part6.smoothing_floor(13):.6f}" == "0.573574"
    assert f"{part6.smoothing_floor(2):.6f}" == "0.325083"


def test_schedule_crossing_and_peak():
    for d, w in ((512, 4000), (64, 400), (4, 400)):
        assert noam_lr(w, d, w) == pytest.approx(1 / math.sqrt(d * w), rel=1e-12)
        assert noam_lr(w - 1, d, w) < noam_lr(w, d, w) > noam_lr(w + 1, d, w)
        assert (w - 1) * w ** -1.5 < (w - 1) ** -0.5 and (w + 1) * w ** -1.5 > (w + 1) ** -0.5
    assert noam_lr(400, 64, 400) == pytest.approx(0.00625)
    assert f"{noam_lr(4000):.10f}" == "0.0006987712"
    assert noam_lr(0, 64, 400) == noam_lr(1, 64, 400)
    assert noam_lr(100, 64, 400) == pytest.approx(0.0015625)
    assert f"{noam_lr(251, 64, 400):.2e}" == "3.92e-03" and f"{noam_lr(501, 64, 400):.2e}" == "5.58e-03"


def test_adam_by_hand_matches_torch_to_the_printed_digit():
    grads = [0.5, -0.2, 0.3]
    hand = part6.adam_by_hand(1.0, grads, [1e-3] * 3)
    real = part6.adam_torch(1.0, grads, lr=1e-3)
    for h, r in zip(hand, real):
        assert f"{h['after']:.15f}" == f"{r:.15f}"
    assert hand[0]["m_hat"] == pytest.approx(0.5) and hand[0]["v_hat"] == pytest.approx(0.25)
    assert hand[0]["update"] == pytest.approx(1e-3, rel=1e-8)     # first step: size = lr
    # bias pattern m_t = (1 - beta1^t) g for a constant gradient
    rows = part6.adam_by_hand(0.0, [2.0] * 3, [1e-3] * 3)
    assert [r["m"] / 2.0 for r in rows] == pytest.approx([0.1, 0.19, 0.271])


def test_training_step_trace_by_hand_equals_torch():
    rows = part6.trace_training_steps(2)
    for r in rows:
        assert r["lr"] == pytest.approx(r["hand_lr"], rel=1e-14)
        assert r["m"] == pytest.approx(r["hand_m"], rel=1e-12)
        assert r["v"] == pytest.approx(r["hand_v"], rel=1e-12)
        assert f"{r['after']:.12f}" == f"{r['hand_after']:.12f}"
    first = rows[0]
    assert first["lr"] == pytest.approx(6.25e-5)
    assert first["grad"] > 0 and first["after"] < first["before"]
    assert abs(first["before"] - first["after"]) == pytest.approx(first["lr"], rel=1e-6)
    assert rows[1]["loss"] < rows[0]["loss"]
    assert rows[1]["lr"] == pytest.approx(2 * rows[0]["lr"])


def test_first_adam_step_moves_every_parameter_by_the_learning_rate():
    """The answer to the lesson's second prediction, on all parameters of the tiny model."""
    model = common.tiny_model().double()
    src, tgt_in, tgt_out = common.tiny_batch()
    opt, _ = part6.make_optimizer_and_scheduler(model, 4, warmup=400)
    before = [p.detach().clone() for p in model.parameters()]
    label_smoothed_loss(model(src, tgt_in), tgt_out).backward()
    opt.step()
    moved = 0
    for p, b in zip(model.parameters(), before):
        big = p.grad.abs() > 1e-6
        moved += int(big.sum())
        assert torch.allclose((p.detach() - b).abs()[big], torch.full_like(b, 6.25e-5)[big], rtol=1e-2)
    assert moved > 100


# ----------------------------------------------------------------- ablations
def test_ablation_zero_grad_accumulates():
    z = part6.ablation_zero_grad()
    assert z["with"][1] == pytest.approx(z["with"][0], rel=1e-12)
    assert z["without"][1] == pytest.approx(2 * z["without"][0], rel=1e-12)


def test_ablation_padding_is_ignored():
    p = part6.ablation_padding()
    per = p["per_position_padded"]
    assert p["padded"] == pytest.approx((per[0] + per[1]) / 2, abs=1e-13)
    assert p["mean_including_pad"] == pytest.approx(sum(per) / 3, abs=1e-13)
    assert abs(p["mean_including_pad"] - p["padded"]) > 0.1
    assert p["real"] != pytest.approx(p["padded"])


def test_ablation_no_warmup_has_the_higher_loss_at_every_printed_step():
    r = part6.ablation_no_warmup()
    assert all(a < b for a, b in zip(r["schedule"], r["constant_peak"]))


def test_make_batch_conventions():
    rev = part6.load_reverse_script()
    torch.manual_seed(3)
    src, tgt_in, tgt_out = rev.make_batch(32)
    assert src.shape == (32, 10) and tgt_in.shape == (32, 11) and tgt_out.shape == (32, 11)
    assert (tgt_in[:, 0] == rev.BOS).all()
    for b in range(32):
        n = int((src[b] != rev.PAD).sum())
        assert 3 <= n <= 10
        assert tgt_out[b, n] == rev.EOS and (tgt_out[b, n + 1:] == rev.PAD).all()
        assert torch.equal(tgt_out[b, :n], src[b, :n].flip(0))
        assert torch.equal(tgt_in[b, 1:n + 1], tgt_out[b, :n])
    assert rev.show([6, 12, 7, 2, 9]) == "3 9 4"


def test_greedy_decode_leaves_eval_mode():
    """Why model.train() is inside the loop (script line 77)."""
    from transformer import greedy_decode
    model = common.tiny_model()
    model.train()
    greedy_decode(model, common.tiny_batch()[0], 4, 1, 2)
    assert model.training is False


# ----------------------------------------------------------------- side effects
def test_import_and_items_write_nothing(tmp_path):
    def snapshot():
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                             capture_output=True, text=True, cwd=common.ROOT).stdout
        return out
    before = snapshot()
    subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'code/transformer_lbl'); import part6"],
                   cwd=common.ROOT, check=True)
    part6.capture(part6.show_logits)
    assert snapshot() == before


def test_experiment_refuses_runs_and_figure_is_deterministic(tmp_path):
    with pytest.raises(SystemExit):
        part6._refuse_runs(common.ROOT / "runs" / "anything")
    a = part6.make_figure(tmp_path / "a.png").read_bytes()
    b = part6.make_figure(tmp_path / "b.png").read_bytes()
    assert a == b
    committed = common.ROOT / "tutorial" / "figures" / "tlbl6_lr_schedule.png"
    assert committed.exists() and committed.read_bytes() == a


def test_experiment_floor_holds_on_a_short_run():
    rows = part6.experiment(seeds=(7,), steps=30)
    # The theorem allows equality; this V=13 float32 run also needs rounding tolerance.
    assert rows[0]["min_smoothed"] >= rows[0]["floor"] - 1e-6
    assert "range" in part6.format_experiment(rows)
