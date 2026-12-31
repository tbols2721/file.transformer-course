"""Part 6 of "The Transformer, line by line": loss, schedule, one training step.

Companion code for tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md.

It imports the reference implementation (code/transformer.py) and the training script
(code/02_train_reverse_task.py); it copies neither. Every function below either does a
computation "by hand" in plain Python floats, so the lesson can show each multiplication,
or prints a transcript that the lesson quotes.

    python code/transformer_lbl/part6.py list            # the named items
    python code/transformer_lbl/part6.py logits          # print one transcript
    python code/transformer_lbl/part6.py snippet adam3   # run a Python block of the lesson
    python code/transformer_lbl/part6.py figure --out tutorial/figures/tlbl6_lr_schedule.png
    python code/transformer_lbl/part6.py experiment --out work/day0/transformer_lbl/part6/mine

Importing this module writes nothing to disk. Only `figure` and `experiment` write, and only
to the path given with --out; `experiment` refuses any path under runs/.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402  (puts code/ on sys.path)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformer import (Transformer, TransformerConfig, label_smoothed_loss,  # noqa: E402
                         make_optimizer_and_scheduler, noam_lr)

ROOT = common.ROOT
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_6_loss_schedule_training_step.md"
SCRIPT = ROOT / "code" / "02_train_reverse_task.py"
OWNED = {"code/transformer.py": (315, 351), "code/02_train_reverse_task.py": (1, 118)}

# The one parameter the lesson follows through a training step.
TRACE_PARAM = "decoder.layers.0.ffn.w_2.weight"
TRACE_INDEX = (0, 0)
TINY_WARMUP = 400


# --------------------------------------------------------------------------- loading
def load_reverse_script():
    """Import code/02_train_reverse_task.py as a module (its name starts with a digit, so a
    plain `import` statement cannot name it). Importing it runs its top level, which calls
    torch.manual_seed(0); it does not train, because of its `if __name__ == "__main__"` guard."""
    spec = importlib.util.spec_from_file_location("train_reverse_task", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_logits(double: bool = False):
    """Logits of the shared tiny model on the shared tiny batch: shape (1, 3, 8)."""
    model = common.tiny_model()
    if double:
        model = model.double()
    src, tgt_in, _ = common.tiny_batch()
    with torch.no_grad():
        return model(src, tgt_in)


# --------------------------------------------------------------------------- by hand
def softmax_by_hand(z):
    """Softmax of a list of floats, one step at a time: exponentials, their sum, the ratios."""
    exps = [math.exp(v) for v in z]
    total = sum(exps)
    return [e / total for e in exps]


def log_softmax_by_hand(z):
    """log-softmax through the log-sum-exp trick: subtract the maximum first."""
    m = max(z)
    lse = m + math.log(sum(math.exp(v - m) for v in z))
    return [v - lse for v in z]


def smoothed_target(V: int, y: int, eps: float = 0.1):
    """The target distribution label_smoothed_loss builds for one position whose true token
    is y: 1 - eps on y, eps / (V - 1) on each of the other V - 1 tokens."""
    return [1.0 - eps if k == y else eps / (V - 1) for k in range(V)]


def pytorch_smoothed_target(V: int, y: int, eps: float = 0.1):
    """The target torch.nn.CrossEntropyLoss(label_smoothing=eps) uses: (1 - eps) one-hot plus
    eps times the uniform distribution over all V classes."""
    return [(1.0 - eps) + eps / V if k == y else eps / V for k in range(V)]


def cross_entropy_by_hand(q, logp):
    """-(sum over k of q[k] * logp[k])."""
    return -sum(qk * lk for qk, lk in zip(q, logp))


def smoothing_floor(V: int, eps: float = 0.1):
    """Entropy of the smoothed target: the lowest value the smoothed loss can take."""
    if eps == 0.0:
        return 0.0
    return -(1.0 - eps) * math.log(1.0 - eps) - eps * math.log(eps / (V - 1))


def adam_by_hand(theta, grads, lrs, beta1=0.9, beta2=0.98, eps=1e-9):
    """Adam for ONE scalar parameter in plain Python floats. grads[i] and lrs[i] are the
    gradient and the learning rate of step i + 1. Returns one row of numbers per step."""
    m, v, rows = 0.0, 0.0, []
    for t, (g, lr) in enumerate(zip(grads, lrs), start=1):
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        update = lr * m_hat / (math.sqrt(v_hat) + eps)
        rows.append({"t": t, "g": g, "lr": lr, "m": m, "v": v, "m_hat": m_hat, "v_hat": v_hat,
                     "update": update, "before": theta, "after": theta - update})
        theta = theta - update
    return rows


def adam_torch(theta, grads, lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-9):
    """The same steps with torch.optim.Adam on a float64 scalar; returns the values after
    each step."""
    p = torch.nn.Parameter(torch.tensor(theta, dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=lr, betas=(beta1, beta2), eps=eps)
    out = []
    for g in grads:
        opt.zero_grad()
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append(p.item())
    return out


def trace_training_steps(n_steps: int = 2):
    """Run n_steps real training steps of the tiny model (float64) on the tiny batch with the
    reference optimizer and schedule, and record everything that changes for TRACE_PARAM at
    TRACE_INDEX, together with the same update recomputed by adam_by_hand."""
    model = common.tiny_model().double()
    model.train()
    src, tgt_in, tgt_out = common.tiny_batch()
    opt, sched = make_optimizer_and_scheduler(model, model.cfg.d_model, warmup=TINY_WARMUP)
    param = dict(model.named_parameters())[TRACE_PARAM]
    rows = []
    for step in range(1, n_steps + 1):
        before = param.data[TRACE_INDEX].item()
        lr = opt.param_groups[0]["lr"]
        logits = model(src, tgt_in)
        loss = label_smoothed_loss(logits, tgt_out, eps=0.1, pad_idx=0)
        opt.zero_grad()
        loss.backward()
        grad = param.grad[TRACE_INDEX].item()
        opt.step()
        sched.step()
        state = opt.state[param]
        rows.append({"step": step, "loss": loss.item(), "before": before, "grad": grad, "lr": lr,
                     "m": state["exp_avg"][TRACE_INDEX].item(),
                     "v": state["exp_avg_sq"][TRACE_INDEX].item(),
                     "after": param.data[TRACE_INDEX].item(),
                     "lr_next": sched.get_last_lr()[0]})
    hand = adam_by_hand(rows[0]["before"], [r["grad"] for r in rows], [r["lr"] for r in rows])
    for r, h in zip(rows, hand):
        r["hand_m"], r["hand_v"], r["hand_after"] = h["m"], h["v"], h["after"]
        r["hand_m_hat"], r["hand_v_hat"], r["hand_update"] = h["m_hat"], h["v_hat"], h["update"]
        r["hand_lr"] = noam_lr(r["step"], 4, TINY_WARMUP)
    return rows


# --------------------------------------------------------------------------- ablations
def ablation_zero_grad():
    """Gradient of one weight after two backward calls, with and without zero_grad between."""
    out = {}
    for label, clear in (("with", True), ("without", False)):
        model = common.tiny_model().double()
        src, tgt_in, tgt_out = common.tiny_batch()
        opt, _ = make_optimizer_and_scheduler(model, 4, warmup=TINY_WARMUP)
        param = dict(model.named_parameters())[TRACE_PARAM]
        values = []
        for _ in range(2):
            if clear:
                opt.zero_grad()
            label_smoothed_loss(model(src, tgt_in), tgt_out).backward()
            values.append(param.grad[TRACE_INDEX].item())
        out[label] = values
    return out


def ablation_padding():
    """Loss of the tiny logits when the last target is real (<eos>) and when it is padding,
    plus the wrong value a plain .mean() over all positions would give."""
    logits = tiny_logits(double=True)
    real = torch.tensor([[6, 7, 2]])
    padded = torch.tensor([[6, 7, 0]])
    V = logits.size(-1)
    logp = logits.log_softmax(-1).view(-1, V)
    dist = torch.full_like(logp, 0.1 / (V - 1))
    dist.scatter_(1, padded.reshape(-1, 1), 0.9)
    per_position = -(dist * logp).sum(-1)
    return {"real": label_smoothed_loss(logits, real).item(),
            "padded": label_smoothed_loss(logits, padded).item(),
            "per_position_padded": per_position.tolist(),
            "mean_including_pad": per_position.mean().item()}


@contextlib.contextmanager
def fixed_threads(n: int = 4):
    """Run a multi-step training loop with a fixed number of PyTorch threads, then restore.

    The thread count decides the order in which sums are added, so the late decimals of a
    300-step run differ between 1 and 4 threads. The transcripts were recorded with 4."""
    before = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(before)


@fixed_threads()
def ablation_no_warmup(steps: int = 300, seed: int = 0):
    """Train the script's model for a few steps with the schedule, and with the schedule's
    PEAK learning rate from step 1 (no warmup). Returns the loss every 50 steps."""
    rev = load_reverse_script()
    peak = noam_lr(400, 64, 400)
    out = {}
    for label in ("schedule", "constant_peak"):
        torch.manual_seed(seed)
        cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64, n_layers=2,
                                n_heads=4, d_ff=256, dropout=0.1, max_len=64)
        model = Transformer(cfg)
        if label == "schedule":
            opt, sched = make_optimizer_and_scheduler(model, 64, warmup=400)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=peak, betas=(0.9, 0.98), eps=1e-9)
            sched = None
        losses = []
        for step in range(1, steps + 1):
            model.train()
            src, tgt_in, tgt_out = rev.make_batch(64)
            loss = label_smoothed_loss(model(src, tgt_in), tgt_out, eps=0.1, pad_idx=rev.PAD)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            if step % 50 == 0:
                losses.append(round(loss.item(), 3))
        out[label] = losses
    return out


# --------------------------------------------------------------------------- transcripts
def show_logits():
    torch.set_printoptions(precision=6, sci_mode=False, linewidth=100)
    src, tgt_in, tgt_out = common.tiny_batch()
    logits = tiny_logits()
    print("src     =", src.tolist(), " shape", tuple(src.shape), "(B, S)")
    print("tgt_in  =", tgt_in.tolist(), "    shape", tuple(tgt_in.shape), "(B, T)")
    print("tgt_out =", tgt_out.tolist(), "    shape", tuple(tgt_out.shape), "(B, T)")
    print("logits shape", tuple(logits.shape), "(B, T, V)")
    for t in range(logits.size(1)):
        row = "  ".join(f"{v:9.6f}" for v in logits[0, t].tolist())
        print(f"logits[0, {t}] = [{row}]")


def show_schedule():
    print("step      paper (d_model=512, warmup=4000)   script (d_model=64, warmup=400)")
    for step in (1, 2, 10, 100, 400, 1000, 2500, 4000, 8000, 16000, 100000):
        print(f"{step:>6}    {noam_lr(step, 512, 4000):.6e}                       "
              f"{noam_lr(step, 64, 400):.6e}")
    print(f"peak, paper : step 4000, lr = {noam_lr(4000, 512, 4000):.10f}")
    print(f"peak, script: step  400, lr = {noam_lr(400, 64, 400):.10f}")


def show_adam3():
    grads = [0.5, -0.2, 0.3]
    hand = adam_by_hand(1.0, grads, [1e-3] * 3)
    real = adam_torch(1.0, grads, lr=1e-3)
    print("theta_0 = 1.0, lr = 0.001, beta1 = 0.9, beta2 = 0.98, eps = 1e-09")
    for h, r in zip(hand, real):
        print(f"step {h['t']}: g = {h['g']:+.1f}")
        print(f"   m = {h['m']:.15f}   m_hat = {h['m_hat']:.15f}")
        print(f"   v = {h['v']:.15f}   v_hat = {h['v_hat']:.15f}")
        print(f"   update = {h['update']:.15f}")
        print(f"   theta by hand   = {h['after']:.15f}")
        print(f"   theta by torch  = {r:.15f}")


def show_step_trace():
    rows = trace_training_steps(2)
    i, j = TRACE_INDEX
    print(f"parameter: {TRACE_PARAM}[{i}, {j}]   (float64 copy of the tiny model)")
    for r in rows:
        print(f"--- training step {r['step']} ---")
        print(f"loss                  = {r['loss']:.12f}")
        print(f"value before          = {r['before']:.12f}")
        print(f"gradient              = {r['grad']:.12f}")
        print(f"learning rate (torch) = {r['lr']:.12e}")
        print(f"learning rate (hand)  = {r['hand_lr']:.12e}")
        print(f"m (torch)             = {r['m']:.12e}")
        print(f"m (hand)              = {r['hand_m']:.12e}")
        print(f"v (torch)             = {r['v']:.12e}")
        print(f"v (hand)              = {r['hand_v']:.12e}")
        print(f"m_hat (hand)          = {r['hand_m_hat']:.12e}")
        print(f"v_hat (hand)          = {r['hand_v_hat']:.12e}")
        print(f"update (hand)         = {r['hand_update']:.12e}")
        print(f"value after (torch)   = {r['after']:.12f}")
        print(f"value after (hand)    = {r['hand_after']:.12f}")
        print(f"lr for the next step  = {r['lr_next']:.12e}")


def show_ablations():
    z = ablation_zero_grad()
    print("gradient of the traced weight after backward call 1 and call 2")
    print(f"  with opt.zero_grad()   : {z['with'][0]:.9f}  {z['with'][1]:.9f}")
    print(f"  without opt.zero_grad(): {z['without'][0]:.9f}  {z['without'][1]:.9f}")
    print(f"  ratio call 2 / call 1 without zero_grad: {z['without'][1] / z['without'][0]:.6f}")
    p = ablation_padding()
    print("loss, last target = <eos> (3 real positions):", f"{p['real']:.6f}")
    print("loss, last target = <pad> (2 real positions):", f"{p['padded']:.6f}")
    print("per-position losses with the pad target     :",
          "  ".join(f"{v:.6f}" for v in p["per_position_padded"]))
    print("mean over ALL 3 positions (the mistake)     :", f"{p['mean_including_pad']:.6f}")


def show_no_warmup():
    r = ablation_no_warmup()
    print("smoothed loss every 50 steps (script's model, seed 0, 300 steps)")
    print("step              " + "  ".join(f"{s:>6}" for s in range(50, 301, 50)))
    print("Eq. 3, warmup 400 " + "  ".join(f"{v:6.3f}" for v in r["schedule"]))
    print("peak lr from step1" + "  ".join(f"{v:6.3f}" for v in r["constant_peak"]))


ITEMS = {
    "logits": show_logits,
    "schedule": show_schedule,
    "adam3": show_adam3,
    "step-trace": show_step_trace,
    "ablations": show_ablations,
    "no-warmup": show_no_warmup,
}


def capture(fn, *args) -> str:
    """Whatever fn prints, as a string without trailing whitespace."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue().rstrip()


# --------------------------------------------------------------------------- lesson blocks
PY_BLOCK = re.compile(r"<!-- py:(?P<id>[\w-]+) -->\n```python\n(?P<code>.*?)\n```", re.S)
OUT_BLOCK = re.compile(r"<!-- out:(?P<id>[\w-]+) -->\n```text\n(?P<out>.*?)\n```", re.S)
RUN_BLOCK = re.compile(r"<!-- run:part6 (?P<id>[\w-]+) -->\n```text\n(?P<out>.*?)\n```", re.S)


def lesson_snippets(text: str | None = None) -> dict[str, str]:
    """Every standalone Python block of the lesson, keyed by its id."""
    text = LESSON.read_text(encoding="utf-8") if text is None else text
    return {m["id"]: m["code"] for m in PY_BLOCK.finditer(text)}


def lesson_outputs(text: str | None = None) -> dict[str, str]:
    text = LESSON.read_text(encoding="utf-8") if text is None else text
    return {m["id"]: m["out"] for m in OUT_BLOCK.finditer(text)}


def lesson_runs(text: str | None = None) -> dict[str, str]:
    text = LESSON.read_text(encoding="utf-8") if text is None else text
    return {m["id"]: m["out"] for m in RUN_BLOCK.finditer(text)}


def run_snippet(code: str) -> None:
    """Execute one lesson block as written, from the repository root, in a fresh namespace."""
    import os
    old = os.getcwd()
    saved_path = list(sys.path)
    os.chdir(ROOT)
    try:
        exec(compile(code, "<lesson block>", "exec"), {"__name__": "__lesson__"})
    finally:
        os.chdir(old)
        sys.path[:] = saved_path
        torch.set_printoptions(profile="default")


# --------------------------------------------------------------------------- figure
@common.default_figure_style
def make_figure(out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=110)
    for ax, (d, w, last, title) in zip(axes, ((512, 4000, 20000, "paper: d_model=512, warmup=4000"),
                                             (64, 400, 2500, "script: d_model=64, warmup=400"))):
        steps = list(range(1, last + 1))
        ax.plot(steps, [d ** -0.5 * s * w ** -1.5 for s in steps], "--", color="#888888",
                lw=1, label="branch 2: step * warmup^-1.5")
        ax.plot(steps, [d ** -0.5 * s ** -0.5 for s in steps], ":", color="#888888",
                lw=1, label="branch 1: step^-0.5")
        ax.plot(steps, [noam_lr(s, d, w) for s in steps], color="#1f5fa8", lw=2,
                label="Eq. 3 (the minimum)")
        peak = noam_lr(w, d, w)
        ax.plot([w], [peak], "o", color="#b03030")
        ax.annotate(f"peak {peak:.2e}\nat step {w}", (w, peak), xytext=(w + last * 0.12, peak * 1.04),
                    fontsize=8)
        ax.set_ylim(0, peak * 1.6)
        ax.set_xlabel("step")
        ax.set_ylabel("learning rate")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- experiment
def _refuse_runs(out: Path) -> Path:
    resolved = Path(out).resolve()
    runs = (ROOT / "runs").resolve()
    if resolved == runs or runs in resolved.parents:
        raise SystemExit("refusing to write under runs/: that tree is author evidence; "
                         "use work/day0/transformer_lbl/part6/mine")
    return resolved


@fixed_threads()
def experiment(seeds=(0, 1, 2), steps: int = 600, eps: float = 0.1):
    """The lesson's experiment: train the script's model for `steps` steps per seed and record
    the smoothed loss and the plain cross-entropy over the last 50 batches, next to the floor."""
    rev = load_reverse_script()
    floor = smoothing_floor(rev.VOCAB, eps)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64, n_layers=2,
                                n_heads=4, d_ff=256, dropout=0.1, max_len=64)
        model = Transformer(cfg)
        opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, warmup=400)
        smooth, plain = [], []
        for _ in range(steps):
            model.train()
            src, tgt_in, tgt_out = rev.make_batch(64)
            logits = model(src, tgt_in)
            loss = label_smoothed_loss(logits, tgt_out, eps=eps, pad_idx=rev.PAD)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            smooth.append(loss.item())
            plain.append(F.cross_entropy(logits.detach().view(-1, rev.VOCAB), tgt_out.view(-1),
                                         ignore_index=rev.PAD).item())
        rows.append({"seed": seed, "steps": steps, "eps": eps, "floor": floor,
                     "min_smoothed": min(smooth), "last50_smoothed": sum(smooth[-50:]) / 50,
                     "min_plain": min(plain), "last50_plain": sum(plain[-50:]) / 50})
    return rows


def format_experiment(rows) -> str:
    lines = [f"floor (entropy of the smoothed target, V=13, eps={rows[0]['eps']}): {rows[0]['floor']:.6f}",
             "seed  steps  min smoothed  last-50 smoothed  min plain CE  last-50 plain CE  min smoothed - floor"]
    for r in rows:
        lines.append(f"{r['seed']:>4}  {r['steps']:>5}  {r['min_smoothed']:12.6f}  {r['last50_smoothed']:16.6f}"
                     f"  {r['min_plain']:12.6f}  {r['last50_plain']:16.6f}  {r['min_smoothed'] - r['floor']:20.6f}")
    gaps = [r["last50_smoothed"] for r in rows]
    lines.append(f"last-50 smoothed loss: mean {sum(gaps) / len(gaps):.6f}, "
                 f"range {min(gaps):.6f} to {max(gaps):.6f} over {len(rows)} seeds")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", help="list, all, snippet, figure, experiment, or one of: " + ", ".join(ITEMS))
    ap.add_argument("name", nargs="?", help="for `snippet`: the id of a Python block in the lesson")
    ap.add_argument("--out", help="output path (figure: a .png; experiment: a directory)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=600)
    a = ap.parse_args(argv)
    if a.item == "list":
        print("items   :", " ".join(ITEMS))
        print("snippets:", " ".join(lesson_snippets()) if LESSON.exists() else "(lesson not found)")
    elif a.item == "all":
        for name, fn in ITEMS.items():
            print(f"===== {name} =====")
            fn()
    elif a.item in ITEMS:
        ITEMS[a.item]()
    elif a.item == "snippet":
        blocks = lesson_snippets()
        if a.name not in blocks:
            raise SystemExit(f"no Python block with id {a.name!r}; try `list`")
        run_snippet(blocks[a.name])
    elif a.item == "figure":
        if not a.out:
            raise SystemExit("figure needs --out PATH.png")
        print("wrote", make_figure(Path(a.out)))
    elif a.item == "experiment":
        if not a.out:
            raise SystemExit("experiment needs --out DIR (for example work/day0/transformer_lbl/part6/mine)")
        out = _refuse_runs(Path(a.out))
        rows = experiment(tuple(a.seeds), a.steps)
        text = format_experiment(rows)
        print(text)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        (out / "raw.txt").write_text(text + "\n", encoding="utf-8")
        print("wrote", out / "results.json", "and", out / "raw.txt")
    else:
        raise SystemExit(f"unknown item {a.item!r}; try `list`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
