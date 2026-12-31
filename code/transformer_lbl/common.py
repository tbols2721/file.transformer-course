"""Shared helpers for the "Transformer, line by line" section.

Two jobs:

1. `tiny_model()` and `tiny_batch()` give every lesson in the section the SAME small,
   seeded Transformer and the SAME example batch, so a number traced in one lesson is the
   number the next lesson starts from.

2. `parse_listings()`, `verify_listings()` and `covered_lines()` keep the lessons honest.
   A lesson quotes source code in a fenced block that is announced by a marker line

       <!-- lbl:code/transformer.py:49-71 -->

   placed immediately before the opening fence. The block must then contain exactly lines
   49 to 71 of that file. `verify_listings()` reports every block that has drifted from the
   file, and `covered_lines()` says which line numbers the section quotes, so a test can
   prove that no line of the file was skipped.

Importing this module writes nothing to disk.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

MARKER = re.compile(r"<!--\s*lbl:(?P<path>[\w./-]+):(?P<a>\d+)-(?P<b>\d+)\s*-->")
SECTION_GLOB = "00_transformer_line_by_line_*.md"


# --------------------------------------------------------------------------- tiny model
def tiny_config():
    """The section's shared configuration: small enough to print every number."""
    from transformer import TransformerConfig
    return TransformerConfig(src_vocab=8, tgt_vocab=8, d_model=4, n_layers=1, n_heads=2,
                             d_ff=8, dropout=0.0, max_len=16, share_embeddings=True,
                             pre_norm=False, pad_idx=0)


def tiny_model(seed: int = 0):
    """A seeded tiny Transformer in eval mode (dropout is 0.0 anyway)."""
    import torch
    from transformer import Transformer
    torch.manual_seed(seed)
    model = Transformer(tiny_config())
    model.eval()
    return model


def tiny_batch():
    """One source sentence with a pad, its shifted-right decoder input and its target.

    Token ids: 0 = <pad>, 1 = <bos>, 2 = <eos>, 3..7 = ordinary tokens.
        src     = [[3, 5, 4, 0]]   (S = 4, last position is padding)
        tgt_in  = [[1, 6, 7]]      (T = 3, starts with <bos>)
        tgt_out = [[6, 7, 2]]      (the same sequence shifted left, ends with <eos>)
    """
    import torch
    src = torch.tensor([[3, 5, 4, 0]])
    tgt_in = torch.tensor([[1, 6, 7]])
    tgt_out = torch.tensor([[6, 7, 2]])
    return src, tgt_in, tgt_out


# --------------------------------------------------------------------------- listings
def read_lines(relpath: str) -> list[str]:
    """Lines of a repository file, without trailing newlines; index 0 is line 1."""
    return (ROOT / relpath).read_text(encoding="utf-8").split("\n")


def parse_listings(markdown: str) -> list[tuple[str, int, int, str]]:
    """Every announced listing in a lesson: (path, first line, last line, block text)."""
    out = []
    lines = markdown.split("\n")
    i = 0
    while i < len(lines):
        m = MARKER.search(lines[i])
        if not m:
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines) or not lines[j].lstrip().startswith("```"):
            out.append((m["path"], int(m["a"]), int(m["b"]), None))
            i += 1
            continue
        k = j + 1
        while k < len(lines) and not lines[k].lstrip().startswith("```"):
            k += 1
        out.append((m["path"], int(m["a"]), int(m["b"]), "\n".join(lines[j + 1:k])))
        i = k + 1
    return out


def verify_listings(lesson: Path) -> list[str]:
    """Human-readable problems with a lesson's listings; an empty list means all match."""
    problems = []
    for path, a, b, block in parse_listings(Path(lesson).read_text(encoding="utf-8")):
        where = f"{Path(lesson).name}: lbl:{path}:{a}-{b}"
        if block is None:
            problems.append(f"{where}: marker is not followed by a fenced block")
            continue
        source = read_lines(path)
        if not (1 <= a <= b <= len(source)):
            problems.append(f"{where}: line range outside the file (1-{len(source)})")
            continue
        want = [s.rstrip() for s in source[a - 1:b]]
        got = [s.rstrip() for s in block.split("\n")]
        if got != want:
            for n, (g, w) in enumerate(zip(got, want), start=a):
                if g != w:
                    problems.append(f"{where}: line {n} differs: lesson {g!r} vs file {w!r}")
                    break
            else:
                problems.append(f"{where}: block has {len(got)} lines, the range has {len(want)}")
    return problems


def covered_lines(lessons, relpath: str) -> set[int]:
    """Line numbers of `relpath` quoted by at least one correct listing in `lessons`."""
    covered: set[int] = set()
    for lesson in lessons:
        for path, a, b, block in parse_listings(Path(lesson).read_text(encoding="utf-8")):
            if path == relpath and block is not None:
                covered.update(range(a, b + 1))
    return covered


def section_lessons() -> list[Path]:
    return sorted((ROOT / "tutorial").glob(SECTION_GLOB))


def default_figure_style(fn):
    """Decorator: draw a figure with Matplotlib's built-in defaults, then restore the caller's settings.

    A figure's bytes depend on the global rcParams. Another module in the same process (a test, a
    notebook cell) may have changed them, and then a byte-for-byte comparison with the tracked PNG
    fails for a reason that has nothing to do with the figure."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        import matplotlib
        with matplotlib.rc_context():
            matplotlib.rcdefaults()
            return fn(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------- recorded machine
# The section's transcripts were printed on one machine. There the tests compare byte for byte.
# Another CPU architecture or torch version changes the last bits of floating-point results (a
# different order of additions inside a matrix product is enough), so the same code prints
# numbers that differ in their last digits. On such a machine the tests compare the same
# transcripts with `transcript_mismatches` below: text exact, numbers within a stated tolerance.
# A result that differs by more than rounding (a training run, a library's error wording) is
# skipped there with a reason; it is never compared loosely.
RECORDED_ON = {"machine": "x86_64", "torch": ("2.15.0",)}

# The tolerances, with the data behind them (runs/review_20261208/spark-port/NOTES.md lists
# every number that differed between the x86_64 laptop and the aarch64 DGX Spark):
ULPS = 1            # units in the last printed digit. Rounding noise moves a value printed with few
#                     digits by one unit at most (0.3186 against 0.3187; 60 such pairs).
RTOL = 5e-6         # relative. float32 carries about 7 significant digits, so a float32 value printed
#                     with 7 to 13 of them shows its noise (about 30 such pairs differ by more than
#                     one unit). Largest seen: 2.3e-6 (0.001281580 against 0.001281583).
RESIDUAL = 1e-5     # a number in scientific notation below this size is a rounding residue
#                     ("largest difference 6.0e-08"): the difference of two nearly equal results.
#                     Largest residue the section prints: 5.7e-06.
RESIDUAL_FACTOR = 100.0   # A residue is noise itself: its digits are not reproducible, only its size.
#                     It may be up to 100 times the recorded one (largest seen: 7 times, 1.43e-09
#                     against 9.97e-09); a smaller one is always accepted.
RESIDUAL_FLOOR = 1e-15    # ... and a recorded 0.0e+00 may print as a residue up to this size
#                     (seen: 1.4e-17, float64). A real error is far above both limits.

# A number is a decimal (0.3186, +1.2, 2.4e-07, 1e-09) or NumPy's bare zero (0. and -0.). Integers,
# shapes such as (1, 3, 4), version strings and words are text and are compared exactly.
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|0\.(?![\w.]))(?![\w]|\.\d)")


class MachineTolerance(UserWarning):
    """Raised as a warning each time a transcript is compared with a tolerance (never silently)."""


def this_machine() -> dict:
    import platform
    import torch
    return {"machine": platform.machine(), "torch": torch.__version__.split("+")[0]}


def on_recorded_machine(recorded_on: dict | None = None) -> bool:
    """True where the transcripts were recorded: same CPU architecture, a recorded torch version."""
    recorded_on = recorded_on or RECORDED_ON
    here = this_machine()
    return here["machine"] == recorded_on["machine"] and here["torch"] in recorded_on["torch"]


def machine_note(recorded_on: dict | None = None) -> str:
    recorded_on = recorded_on or RECORDED_ON
    here = this_machine()
    return (f"recorded on {recorded_on['machine']} with torch {' or '.join(recorded_on['torch'])}; "
            f"this machine is {here['machine']} with torch {here['torch']}")


def _unit(token: str) -> float:
    """The value of one unit in the last printed digit: 0.001 for '2.117', 1e-09 for '6.0e-08'."""
    mantissa, _, exponent = token.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 10.0 ** (int(exponent or 0) - decimals)


# Set TRANSCRIPT_TOLERANCE_LOG=<file> to append one line for every pair of numbers that differed:
# rule applied, recorded, here, difference in units of the last digit, relative difference.
def numbers_agree(recorded: str, got: str, *, ulps: float = ULPS, rtol: float = RTOL, atol: float = 0.0) -> bool:
    """Do two printed numbers agree within rounding noise? (The rule is the comment block above.)
    `atol` is an extra absolute tolerance; it is 0 unless a test asks for one by name and says why."""
    if recorded == got:
        return True
    r, g = float(recorded), float(got)
    # The smaller unit of the two: '0.0e+00' has a last digit worth 0.1, which must not become a tolerance.
    unit = min(_unit(recorded), _unit(got))
    # A residue is a measured value printed like 6.0e-08. A constant such as "tolerance 1e-6" has no
    # decimal point and never falls under the residue rule.
    scientific = all("e" in token.lower() and "." in token for token in (recorded, got))
    if abs(g - r) <= max(atol, ulps * unit + rtol * abs(r)):
        rule = "last digits"
    elif scientific and abs(r) < RESIDUAL and abs(g) <= max(RESIDUAL_FACTOR * abs(r), RESIDUAL_FLOOR):
        rule = "residue"
    else:
        rule = "REFUSED"
    log = os.environ.get("TRANSCRIPT_TOLERANCE_LOG")     # evidence: every pair of numbers that differed
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(f"{rule}\t{recorded}\t{got}\t{abs(g - r) / unit:.3g}\t{abs(g - r) / abs(r) if r else float('inf'):.3g}\n")
    return rule != "REFUSED"


def _text_parts(line: str) -> list[str]:
    """The text around the numbers. Runs of spaces count as one: a column is padded to the width
    and sign of its number, so '[ 0.000000 -0.000000]' and '[0.000000 0.000000]' have equal text."""
    return [" ".join(part.split()) for part in NUMBER.split(line)]


def line_mismatch(recorded: str, got: str, *, ulps: float = ULPS, rtol: float = RTOL, atol: float = 0.0) -> str | None:
    """None if two transcript lines agree (text exact, numbers within tolerance), else the reason."""
    if recorded == got:
        return None
    if _text_parts(recorded) != _text_parts(got):
        return "the text differs"
    wrong = [f"{r} -> {g}" for r, g in zip(NUMBER.findall(recorded), NUMBER.findall(got))
             if not numbers_agree(r, g, ulps=ulps, rtol=rtol, atol=atol)]
    return f"number outside tolerance (recorded -> here): {', '.join(wrong)}" if wrong else None


def transcript_mismatches(recorded: str, got: str, *, ulps: float = ULPS, rtol: float = RTOL, atol: float = 0.0,
                          not_compared: tuple = (), masked: tuple = ()) -> tuple[list[str], list[str]]:
    """Compare two transcripts line by line with the tolerance. Returns (problems, notes).
    An empty `problems` means they agree.

    `not_compared` is a sequence of (regular expression, reason). A RECORDED line that matches one
    is left out of the comparison (the other transcript must still have a line there); if the two
    lines differ, `notes` says so. Use it for one line a library words differently, nothing more.

    `masked` is a sequence of (regular expression with one group, reason). Where the expression
    matches a line of both transcripts, the text of its group is left out of the comparison and the
    rest of the line is compared as usual; if the two group texts differ, `notes` says so.
    """
    return _compare(recorded, got, ulps, rtol, atol, not_compared, masked)[:2]


def _compare(recorded, got, ulps, rtol, atol, not_compared, masked=()):
    """(problems, notes, number of lines that differ but agree within the tolerance)."""
    a, b = recorded.split("\n"), got.split("\n")
    problems, notes, tolerated = [], [], 0
    if len(a) != len(b):
        problems.append(f"{len(a)} lines recorded, {len(b)} lines here")
    for n, (x, y) in enumerate(zip(a, b), start=1):
        reason = next((why for pattern, why in not_compared if re.search(pattern, x)), None)
        if reason is not None:
            if x != y:
                notes.append(f"line {n} not compared ({reason}): recorded {x!r}, here {y!r}")
            continue
        for pattern, reason in masked:
            mx, my = re.search(pattern, x), re.search(pattern, y)
            if mx and my:
                if mx.group(1) != my.group(1):
                    notes.append(f"line {n}: {mx.group(1)!r} recorded, {my.group(1)!r} here, not compared ({reason})")
                x = x[:mx.start(1)] + "<not compared>" + x[mx.end(1):]
                y = y[:my.start(1)] + "<not compared>" + y[my.end(1):]
        why = line_mismatch(x, y, ulps=ulps, rtol=rtol, atol=atol)
        if why:
            problems.append(f"line {n}: {why}\n    recorded: {x!r}\n    here:     {y!r}")
        tolerated += x != y and not why
    return problems, notes, tolerated


def _first_difference(recorded: str, got: str) -> str:
    a, b = recorded.split("\n"), got.split("\n")
    for n, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return f"line {n}:\n    recorded: {x!r}\n    here:     {y!r}"
    return f"{len(a)} lines recorded, {len(b)} lines here"


def assert_transcript(recorded: str, got: str, what: str = "transcript", *, recorded_on: dict | None = None,
                      ulps: float = ULPS, rtol: float = RTOL, atol: float = 0.0, not_compared: tuple = (),
                      masked: tuple = ()) -> list[str]:
    """`got` (printed now) must be the recorded transcript.

    On the recorded machine: byte for byte. On any other machine: text exact and numbers within
    the tolerance, with a MachineTolerance warning that says so. Returns the notes about text
    that was not compared (always empty on the recorded machine, where `not_compared` and `masked`
    do nothing); pass them to `skip_if_notes`.
    """
    if on_recorded_machine(recorded_on):
        assert got == recorded, f"{what} is out of step, first difference at {_first_difference(recorded, got)}"
        return []
    import warnings
    problems, notes, tolerated = _compare(recorded, got, ulps, rtol, atol, not_compared, masked)
    assert not problems, (f"{what} is out of step beyond the machine tolerance ({machine_note(recorded_on)}):\n"
                          + "\n".join(problems[:12]) + (f"\n... and {len(problems) - 12} more" if len(problems) > 12 else ""))
    if tolerated:
        warnings.warn(f"transcript compared with a tolerance, not byte for byte (text exact; numbers within {ulps:g} "
                      f"unit{'' if ulps == 1 else 's'} of the last printed digit or {rtol:g} relative{f' or {atol:g} absolute' if atol else ''}; "
                      "rounding residues by size): "
                      f"{machine_note(recorded_on)}", MachineTolerance, stacklevel=2)
    return notes


def assert_transcript_within(block: str, full: str, what: str = "transcript", **options) -> list[str]:
    """`block` (recorded) must be a run of whole lines of `full` (printed now); same rule as above."""
    if on_recorded_machine(options.get("recorded_on")):
        assert "\n" + block + "\n" in "\n" + full + "\n", f"{what} is out of step: the block is not in the output"
        return []
    want, have = block.split("\n"), full.split("\n")
    tolerances = {k: options[k] for k in ("ulps", "rtol", "atol", "not_compared", "masked") if k in options}
    for start in range(len(have) - len(want) + 1):
        window = "\n".join(have[start:start + len(want)])
        if not transcript_mismatches(block, window, **tolerances)[0]:
            return assert_transcript(block, window, what, **options)
    raise AssertionError(f"{what} is out of step beyond the machine tolerance ({machine_note(options.get('recorded_on'))}): "
                         f"no run of {len(want)} lines of the output agrees with the block starting {want[0]!r}")


def for_this_torch(recorded: str, recorded_on: dict | None = None) -> str:
    """A transcript that prints the torch version, as it must read on this machine: the recorded
    '(torch 2.15.0)' becomes '(torch <installed version>)'. Unchanged on the recorded machine."""
    recorded_on = recorded_on or RECORDED_ON
    here = this_machine()["torch"]
    for version in recorded_on["torch"]:
        recorded = recorded.replace(f"(torch {version})", f"(torch {here})")
    return recorded


def skip_off_recorded_machine(what: str, why: str, recorded_on: dict | None = None) -> None:
    """Skip a check whose result legitimately differs on another machine by more than rounding."""
    if not on_recorded_machine(recorded_on):
        import pytest
        recorded_on = recorded_on or RECORDED_ON
        pytest.skip(f"{what} not compared: {why}; {machine_note(recorded_on)}. To check it byte for byte, run this "
                    f"test on {recorded_on['machine']} with torch=={recorded_on['torch'][-1]}")


def skip_if_notes(notes: list[str], recorded_on: dict | None = None) -> None:
    """End a test that passed except for lines left out of the comparison: report them as a skip."""
    if notes:
        import pytest
        recorded_on = recorded_on or RECORDED_ON
        pytest.skip(f"everything else agreed; {'; '.join(notes)}; {machine_note(recorded_on)}. To check these lines "
                    f"byte for byte, run this test on {recorded_on['machine']} with torch=={recorded_on['torch'][-1]}")


def transcript_for_prose(recorded: str, run, recorded_on: dict | None = None) -> str:
    """The text in which a number quoted by the lesson's prose must appear.

    On the recorded machine: what the code prints now (`run()`). On another machine the last digits
    differ, so it is the lesson's transcript; the transcript tests compare that with what the code
    prints there (text exact, numbers within the tolerance). A MachineTolerance warning says so.
    """
    if on_recorded_machine(recorded_on):
        return run()
    import warnings
    warnings.warn("prose number looked up in the lesson's transcript, not in a fresh run (the transcript itself "
                  f"is compared with the fresh run within a tolerance): {machine_note(recorded_on)}", MachineTolerance, stacklevel=2)
    return recorded


def check_recorded(notes: list[str], what: str, got, recorded, why: str, recorded_on: dict | None = None) -> None:
    """A value that depends on more than rounding (the outcome of a training run, say).

    On the recorded machine it must equal the recorded value. On another machine a different value
    is not an error, but it is not accepted silently either: it is added to `notes`, and the test
    ends with `skip_if_notes(notes)`, which reports it.
    """
    if on_recorded_machine(recorded_on):
        assert got == recorded, f"{what}: {got!r} here, {recorded!r} recorded"
    elif got != recorded:
        notes.append(f"{what} not compared ({why}): recorded {recorded!r}, here {got!r}")
