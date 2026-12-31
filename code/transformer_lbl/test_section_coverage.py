"""Section-wide checks for "The Transformer, line by line".

1. Every section lesson that exists quotes source code exactly (`common.verify_listings`).
2. When all eleven lessons exist, their listings together cover every line of
   code/transformer.py (1-427) and of code/02_train_reverse_task.py (1-118). While some
   lessons are still missing, the test SKIPS and its message names the uncovered ranges.
3. It reports the covered percentage of code/09_transformer_numpy_backprop.py.

Run `python code/transformer_lbl/test_section_coverage.py` for the report as plain text.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SRC = "code/transformer.py"
TRAIN = "code/02_train_reverse_task.py"
NUMPY = "code/09_transformer_numpy_backprop.py"
N_LINES = {SRC: 427, TRAIN: 118, NUMPY: 883}

# The section's ownership table: file -> (first line, last line, lesson number k).
OWNERSHIP = {
    SRC: [(1, 22, 0), (23, 45, 1), (46, 71, 2), (72, 109, 3), (110, 175, 4), (176, 210, 5),
          (211, 245, 1), (246, 264, 2), (265, 314, 5), (315, 351, 6), (352, 411, 7),
          (412, 427, 1)],
    TRAIN: [(1, 118, 6)],
    NUMPY: [(1, 171, 8), (172, 301, 9), (302, 320, 8), (321, 346, 9), (347, 380, 8),
            (381, 428, 9), (429, 451, 8), (452, 614, 9), (615, 883, 10)],
}
SLUGS = {
    0: "0_map_and_how_to_read", 1: "1_config_embeddings_positions", 2: "2_attention_and_masks",
    3: "3_multi_head_attention", 4: "4_feed_forward_residual_norm_encoder",
    5: "5_decoder_and_full_model", 6: "6_loss_schedule_training_step",
    7: "7_greedy_and_beam_decoding", 8: "8_backward_pass_part_1", 9: "9_backward_pass_part_2",
    10: "10_whole_model_by_hand",
}


def lesson_path(k: int) -> Path:
    return common.ROOT / "tutorial" / f"00_transformer_line_by_line_{SLUGS[k]}.md"


def existing() -> dict[int, Path]:
    return {k: lesson_path(k) for k in SLUGS if lesson_path(k).exists()}


def verified_lines(lessons, relpath: str) -> set[int]:
    """Lines of `relpath` quoted by a listing whose text equals the file (drifted ones do not count)."""
    source = [s.rstrip() for s in common.read_lines(relpath)]
    covered: set[int] = set()
    for lesson in lessons:
        for path, a, b, block in common.parse_listings(Path(lesson).read_text(encoding="utf-8")):
            if path != relpath or block is None or not (1 <= a <= b <= len(source)):
                continue
            if [s.rstrip() for s in block.split("\n")] == source[a - 1:b]:
                covered.update(range(a, b + 1))
    return covered


def ranges(lines) -> str:
    """[1, 2, 3, 7, 8] -> '1-3, 7-8'."""
    out, run = [], []
    for n in sorted(lines):
        if run and n == run[-1] + 1:
            run.append(n)
        else:
            if run:
                out.append(run)
            run = [n]
    if run:
        out.append(run)
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in out)


def uncovered_by_owner(relpath: str) -> dict[int, list[int]]:
    covered = verified_lines(existing().values(), relpath)
    out: dict[int, list[int]] = {}
    for a, b, k in OWNERSHIP[relpath]:
        missing = [n for n in range(a, b + 1) if n not in covered]
        if missing:
            out.setdefault(k, []).extend(missing)
    return out


def report() -> str:
    have = existing()
    lines = [f"lessons present: {len(have)} of {len(SLUGS)}"
             + ("" if len(have) == len(SLUGS) else
                "; missing: " + ", ".join(str(k) for k in SLUGS if k not in have))]
    for rel in (SRC, TRAIN, NUMPY):
        covered = verified_lines(have.values(), rel)
        pct = 100.0 * len(covered) / N_LINES[rel]
        lines.append(f"{rel}: {len(covered)} of {N_LINES[rel]} lines quoted ({pct:.1f} %)")
        for k, missing in sorted(uncovered_by_owner(rel).items()):
            state = "present" if k in have else "not written yet"
            lines.append(f"    lesson {k} ({state}) has not quoted lines {ranges(missing)}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------- tests
def test_ownership_table_owns_every_line_exactly_once():
    for rel, table in OWNERSHIP.items():
        source = common.read_lines(rel)
        n = len(source) - (1 if source[-1] == "" else 0)
        assert n == N_LINES[rel], f"{rel} now has {n} lines; the section was written for {N_LINES[rel]}"
        owned = sorted(line for a, b, _ in table for line in range(a, b + 1))
        assert owned == list(range(1, n + 1)), f"{rel}: a line is unowned or owned twice"


def test_ownership_table_matches_part0():
    import part0
    assert part0.OWNERSHIP == OWNERSHIP
    assert part0.LESSON_SLUGS == SLUGS


def test_section_glob_finds_only_known_lessons():
    known = {lesson_path(k).name for k in SLUGS}
    found = {p.name for p in common.section_lessons()}
    assert found <= known, f"unexpected section files: {sorted(found - known)}"


@pytest.mark.parametrize("k", list(SLUGS))
def test_listings_match_the_source(k):
    path = lesson_path(k)
    if not path.exists():
        pytest.skip(f"lesson {k} ({path.name}) is not written yet")
    problems = common.verify_listings(path)
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("rel", [SRC, TRAIN])
def test_every_line_is_quoted_once_all_lessons_exist(rel):
    missing_lessons = [k for k in SLUGS if k not in existing()]
    gaps = uncovered_by_owner(rel)
    text = "; ".join(f"lesson {k}: lines {ranges(v)}" for k, v in sorted(gaps.items()))
    if missing_lessons:
        pytest.skip(f"lessons not written yet: {missing_lessons}. {rel} lines not yet quoted -> "
                    + (text or "none"))
    assert not gaps, f"{rel}: lines not quoted by any correct listing -> {text}"


def test_report_numpy_backprop_coverage(capsys):
    covered = verified_lines(existing().values(), NUMPY)
    pct = 100.0 * len(covered) / N_LINES[NUMPY]
    assert 0.0 <= pct <= 100.0
    with capsys.disabled():
        print(f"\n[section coverage] {NUMPY}: {len(covered)} of {N_LINES[NUMPY]} lines quoted ({pct:.1f} %)")


def test_ranges_helper():
    assert ranges([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"
    assert ranges([]) == ""


if __name__ == "__main__":
    print(report())
