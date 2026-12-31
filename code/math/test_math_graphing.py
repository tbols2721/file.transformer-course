"""Tests for Math 1C: Graphing (code/math/graphing.py and tutorial/00_math_foundations_1c_graphing.md).

Four kinds of check:
  1. every quantity the lesson quotes, recomputed from independent hand fixtures;
  2. every figure, inspected as Matplotlib objects (labels, scales, lines), never as pixels;
  3. the CLI writes only where it is told to, and importing writes nothing;
  4. the lesson stays in step: its [run here] transcripts equal the CLI's output, and every
     Python snippet runs as written, prints the quoted table and draws the module's figure.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import os
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/graphing.py"
BOOK = ROOT / "tutorial/00_math_foundations_1c_graphing.md"
FIGDIR = ROOT / "tutorial/figures"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


g = _load("graphing_math1c", SCRIPT)
reader = _load("lesson_reader_math1c", ROOT / "code/research/lesson.py")
TEXT = BOOK.read_text()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", text)]


# ----------------------------------------------------------------------------- 1. quantities
def test_slopes_and_lines():
    assert g.slope((1, 3), (4, 9)) == 2
    assert g.slope((4, 9), (1, 3)) == 2  # order does not matter when kept consistent
    assert g.slope((0, 4), (2, 0)) == -2
    assert g.slope((-1, 3), (4, 3)) == 0
    assert g.slope((2, -1), (2, 3)) is None
    assert g.slope((1, 2), (3, 7)) == 2.5 and (7 - 2) // (3 - 1) == 2
    assert g.line_through((1, 3), (4, 9)) == (2, 1)
    assert g.x_intercept(2, 1) == -0.5 and g.x_intercept(0, 3) is None
    assert g.line_through((2, 1), (6, 3)) == (0.5, 0)
    with pytest.raises(ValueError):
        g.line_through((2, -1), (2, 3))


def test_quadratics_and_intersections():
    assert g.quadratic_vertex(1, -2, -3) == (1, -4)
    assert g.quadratic_roots(1, -2, -3) == (-1, 3)
    assert g.quadratic_roots(1, -6, 8) == (2, 4) and g.quadratic_vertex(1, -6, 8) == (3, -1)
    assert g.quadratic_roots(1, -2, 1) == (1,) and g.quadratic_roots(1, 0, 1) == ()
    for x in range(-5, 6):
        assert g.parabola(x) == (x - 3) * (x + 1)
        assert g.parabola(x) == (x - 1) ** 2 - 4
    # x^2 - 1 = x + 1  <=>  (x - 2)(x + 1) = 0
    meets = [x for x in range(-3, 4) if g.meet_parabola(x) == g.meet_line(x)]
    assert meets == [-1, 2] and [g.meet_line(x) for x in meets] == [0, 3]
    assert g.quadratic_roots(1, -1, -2) == (-1, 2)
    assert 1.4 ** 2 < 2 < 1.5 ** 2  # the bracketing rows for sqrt(2)


def test_reading_table_crossings_and_turns():
    xs, ys = g.cubic_table()
    assert xs == [F(-5, 2) + F(1, 2) * i for i in range(11)]
    assert [F(y).limit_denominator(1000) for y in ys] == [
        F(-65, 8), -2, F(9, 8), 2, F(11, 8), 0, F(-11, 8), -2, F(-9, 8), 2, F(65, 8)]
    assert g.sign_changes(xs, ys) == [("between", -2.0, -1.5), ("at", 0.0, 0.0), ("between", 1.5, 2.0)]
    assert g.local_extrema(xs, ys) == [("max", -1.0, 2.0), ("min", 1.0, -2.0)]
    assert max(ys) == 8.125 and xs[ys.index(max(ys))] == 2.5
    assert all(g.cubic(r) == pytest.approx(0, abs=1e-12) for r in (-math.sqrt(3), 0, math.sqrt(3)))
    # These identities establish the actual turns; comparing table rows does not.
    for x in (F(-5, 2), F(-1), F(-1, 3), F(0), F(1), F(7, 4), F(5, 2)):
        assert g.cubic(x) - 2 == (x + 1) ** 2 * (x - 2)
        assert g.cubic(x) + 2 == (x - 1) ** 2 * (x + 2)


def test_running_mean_by_hand_and_lag():
    assert g.running_mean([9, 7, 8, 4, 5], 3) == pytest.approx([8, 19 / 3, 17 / 3])
    assert g.running_mean([10, 8, 9, 5, 4, 6], 4) == pytest.approx([8, 6.5, 6])
    assert g.running_mean([1, 2, 3], 1) == [1, 2, 3]
    with pytest.raises(ValueError):
        g.running_mean([1, 2], 0)
    loss = g.synthetic_loss()
    assert loss == g.synthetic_loss() and len(loss) == 200 and min(loss) > 0
    smooth = g.running_mean(loss, 10)
    assert len(smooth) == 191
    assert smooth[0] == pytest.approx(sum(loss[:10]) / 10)
    assert smooth[0] > loss[9]  # the lag quoted in C.20: the mean remembers higher, earlier values
    assert round(loss[9], 4) == 1.7194 and round(smooth[0], 4) == 2.0867
    assert round(min(loss), 4) == 0.2596 and loss.index(min(loss)) == 159
    late = smooth[100 - 9:]
    assert round(min(late), 4) == 0.3655 and round(max(late), 4) == 0.4543


def test_descent_steps_halve_the_distance():
    rows = g.descent_steps()
    assert [r[1] for r in rows] == [0, 1.5, 2.25, 2.625, 2.8125, 2.90625]
    assert [r[2] for r in rows] == [9, 2.25, 0.5625, 0.140625, 0.03515625, 0.0087890625]
    assert [r[3] for r in rows] == [-6, -3, -1.5, -0.75, -0.375, -0.1875]
    for (_, w, _, _), (_, w_next, _, _) in zip(rows, rows[1:]):
        assert 3 - w_next == (3 - w) / 2
    assert round((g.descent_loss(0.001) - g.descent_loss(0)) / 0.001, 6) == -5.999
    # Adding the slope instead walks uphill, as C.22's common mistake says.
    assert g.descent_loss(0 + 0.25 * g.descent_slope(0)) == 20.25


def test_small_facts_quoted_in_the_lesson():
    assert [g.quadrant(*p) for p in g.QUADRANT_POINTS] == [
        "quadrant I", "quadrant I", "quadrant II", "quadrant III", "quadrant IV",
        "on an axis (no quadrant)", "on an axis (no quadrant)"]
    assert len(np.arange(1, 1.3, 0.1)) == 4 and 1.3 - 1 == 0.30000000000000004
    assert np.linspace(0, 5, 5).tolist() == [0, 1.25, 2.5, 3.75, 5]
    assert [1, 2, 3] * 2 == [1, 2, 3, 1, 2, 3] and (np.array([1, 2, 3]) * 2).tolist() == [2, 4, 6]
    assert g.sigmoid(0) == 0.5 and g.sigmoid(-2) == pytest.approx(1 - g.sigmoid(2))
    assert math.tanh(1.3) == pytest.approx(2 * g.sigmoid(2.6) - 1)
    assert [g.relu(x) for x in (-3, 0, 3, -0.5, 2.5)] == [0, 0, 3, 0, 2.5]
    assert [math.log2(2 ** x) for x in range(-2, 4)] == [-2, -1, 0, 1, 2, 3]
    assert g.word_counts(g.CHART_SENTENCE) == {"the": 3, "cat": 1, "sat": 1, "on": 1, "mat": 1, "end": 1}
    values = np.random.default_rng(1).normal(0, 1, 200)
    counts = g.histogram_counts(values, g.CHART_EDGES)
    assert counts == [5, 29, 66, 83, 13, 4] and sum(counts) == 200
    assert counts == np.histogram(values, bins=g.CHART_EDGES)[0].tolist()
    assert g.HEATMAP_WEIGHTS.sum(axis=1).tolist() == pytest.approx([1, 1, 1, 1])
    assert np.all(np.triu(g.HEATMAP_WEIGHTS, k=1) == 0)  # nothing above the diagonal
    assert round(100 * 2.0 / 90.0, 2) == 2.22


def test_sampling_gap_respects_the_theorem_and_shrinks_by_four():
    rng = np.random.default_rng(123)
    for n in (5, 9, 17, 33, 65, 129):
        for phase in rng.uniform(0, 2 * math.pi, 8):
            assert g.max_gap(n, phase) <= g.interpolation_bound(n) + 1e-12
    assert g.max_gap(5, 0.0) == pytest.approx(1.0, abs=1e-3)  # every sample on a zero: the wave vanishes
    assert g.max_gap(9, 0.0) == pytest.approx(0.2105, abs=1e-4)
    ratios = [g.max_gap(n, 0.3) / g.max_gap(2 * n - 1, 0.3) for n in (17, 33, 65)]
    assert all(3.8 < r < 4.2 for r in ratios)
    assert np.allclose(np.sin(np.linspace(0, 4 * np.pi, 5)), 0, atol=1e-15)


def test_histogram_endpoints_agree_with_numpy_and_matplotlib():
    # The seeded lesson sample has no value exactly on the last edge.
    cases = [([3], [0, 0, 0, 0, 0, 1]),
             ([-4, -3, -2, -1, 0, 1, 2, 3, 4], [1, 1, 1, 1, 1, 2])]
    for values, expected in cases:
        assert g.histogram_counts(values, g.CHART_EDGES) == expected
        assert np.histogram(values, bins=g.CHART_EDGES)[0].tolist() == expected
        fig, ax = plt.subplots()
        counts, _, _ = ax.hist(values, bins=g.CHART_EDGES)
        assert counts.tolist() == expected
        plt.close(fig)


def test_experiment_rows_reproduce_the_reference_csv():
    rows = g.experiment_rows([5, 9, 17, 33, 65, 129], [0, 1, 2, 3, 4])
    reference = (ROOT / "runs/math_graphing_20261208/reference/results.csv").read_text().splitlines()[1:]
    assert len(rows) == len(reference) == 30
    for row, line in zip(rows, reference):
        points, seed, phase, gap, bound = line.split(",")
        assert (row["points"], row["seed"]) == (int(points), int(seed))
        assert row["gap"] == pytest.approx(float(gap), abs=1e-9)
        assert row["bound"] == pytest.approx(float(bound), abs=1e-9)
    first_below = min(r["points"] for r in rows
                      if all(s["gap"] < 0.01 for s in rows if s["points"] == r["points"]))
    assert first_below == 65


# Independent fixtures: the numbers each table must print, in order, built from the hand tables
# in the lesson (not from graphing.py). A number glued to letters, such as the 2 in "log2", is skipped.
def _fixture_number_line():
    rows = [v for x in (-3, -1.5, 0, 2, 3.5) for v in (x, abs(x))]
    return rows + [-3, 2, 5]


def _fixture_table_points():
    xs = [-2, -1, 0, 1, 2, 3]
    ys = [2 * x + 1 for x in xs]
    rows = [v for x, y in zip(xs, ys) for v in (x, 2, x, 1, y)]
    return rows + xs + ys + [v for x, y in zip(xs, ys) for v in (x, y)]


def _fixture_parabola():
    rows = [v for x in range(-2, 5) for v in (x, x * x - 2 * x - 3, 3, 1, (x - 3) * (x + 1))]
    return rows + [1, -4, -1, 3, -3]


def _fixture_exp_log():
    return [v for x in range(-2, 4) for v in (x, 2, 2.0 ** x, 2.0 ** x, float(x))]


def _fixture_log_axis():
    return [v for x in range(0, 11, 2) for v in (x, 2, 2 ** x, round(math.log10(2 ** x), 3))]


def _fixture_descent():
    rows, w = [], 0.0
    for step in range(6):
        rows += [step, w, round((w - 3) ** 2, 6), 2 * (w - 3)]
        w -= 0.25 * 2 * (w - 3)
    return [0, -5.999, 2, 3, -6] + rows


TABLE_FIXTURES = {
    "number_line": _fixture_number_line(),
    "table_points": _fixture_table_points(),
    # slope (9 - 3)/(4 - 1) = 2; b = 3 - 2*1 = 1; check 2*4 + 1 = 9; y-intercept (0, 1); x-intercept (-1/2, 0)
    "line_equation": [9, 3, 4, 1, 2, 3, 2, 1, 1, 2, 1, 2, 4, 1, 9, 0, 1, -0.5, 0],
    "parabola": _fixture_parabola(),
    "exp_log": _fixture_exp_log(),
    "log_axis": _fixture_log_axis(),
    "descent": _fixture_descent(),
}


@pytest.mark.parametrize("name", list(TABLE_FIXTURES))
def test_tables_match_independent_fixtures(name):
    got = numbers(g.render_table(name))
    assert got == pytest.approx([float(v) for v in TABLE_FIXTURES[name]], abs=5e-7), got


def test_intersection_and_slopes_tables_state_the_quoted_answers():
    out = g.render_table("intersection")
    assert out.count("<- the graphs meet") == 2
    assert "check x = -1: parabola 0, line 0, equal? True" in out
    assert "check x =  2: parabola 3, line 3, equal? True" in out
    assert "x = 1.4: x**2 - 2 = -0.04" in out and "x = 1.5: x**2 - 2 = +0.25" in out
    out = g.render_table("slopes")
    for fragment in ("slope = 2.0", "slope = -2.0", "slope = 0.0", "slope = undefined (run is 0)",
                     "rise / run  = 2.5", "rise // run = 2"):
        assert fragment in out


# ----------------------------------------------------------------------------- 2. figures
def axes_of(fig):
    """Plotting axes, without colour-bar axes."""
    return [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]


def data_lines(ax):
    """Lines that are not the full-width axhline/axvline guides."""
    return [ln for ln in ax.lines if ln.get_transform() == ax.transData]


@pytest.mark.parametrize("name", list(g.FIGURES))
def test_every_figure_is_labelled(name):
    fig = g.FIGURES[name]()
    assert fig.get_dpi() > 0
    axes = axes_of(fig)
    for ax in axes:
        assert ax.get_xlabel(), (name, "x label missing")
        assert ax.get_title() or fig.get_suptitle(), (name, "title missing")
        if name == "number_line":  # a number line has one axis by design
            continue
        # A panel may rely on a labelled neighbour it shares its y-axis with, or on word tick labels.
        shared = [o for o in axes if o is not ax and ax.get_shared_y_axes().joined(ax, o) and o.get_ylabel()]
        words = [t.get_text() for t in ax.get_yticklabels() if re.search(r"[a-z]", t.get_text())]
        assert ax.get_ylabel() or shared or words, (name, "y label missing")


def test_figure_details_match_the_prose():
    fig = g.figure_log_axis()
    lin, log = axes_of(fig)
    assert (lin.get_yscale(), log.get_yscale()) == ("linear", "log")
    for ax in (lin, log):
        (line,) = ax.lines
        assert list(line.get_ydata()) == [2 ** x for x in range(11)]

    fig = g.figure_loss_curve()
    lin, log = axes_of(fig)
    assert log.get_yscale() == "log" and lin.get_yscale() == "linear"
    for ax in (lin, log):
        raw, smooth = ax.lines
        assert len(raw.get_xdata()) == 200 and len(smooth.get_xdata()) == 191
        assert smooth.get_xdata()[0] == 9
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["raw loss (noisy)", "running mean, window 10"]

    fig = g.figure_heatmap()
    (ax,) = axes_of(fig)
    assert len(ax.images) == 1 and len(fig.axes) == 2
    assert fig.axes[1].get_ylabel() == "weight (0 = none, 1 = all)"
    assert [t.get_text() for t in ax.get_xticklabels()] == g.HEATMAP_TOKENS
    assert [t.get_text() for t in ax.get_yticklabels()] == g.HEATMAP_TOKENS
    assert len(ax.texts) == 16 and ax.images[0].get_clim() == (0, 1)
    assert ax.get_ylim()[0] > ax.get_ylim()[1]  # imshow puts row 0 at the top

    fig = g.figure_descent()
    (ax,) = axes_of(fig)
    curve, steps = data_lines(ax)
    assert list(steps.get_xdata()) == [r[1] for r in g.descent_steps()]
    assert len([c for c in ax.texts]) == 5  # five arrows between six steps

    fig = g.figure_exp_log()
    (ax,) = axes_of(fig)
    assert ax.get_aspect() == 1.0 and len(data_lines(ax)) == 4

    fig = g.figure_reciprocal()
    wrong, fixed = axes_of(fig)
    assert len(data_lines(wrong)) == 1 and len(data_lines(fixed)) == 2
    xs = np.asarray(data_lines(wrong)[0].get_xdata())
    assert xs[9] < 0 < xs[10]  # the false segment crosses x = 0
    for line in data_lines(fixed):
        assert np.all(np.abs(line.get_xdata()) >= 0.1)

    fig = g.figure_sampling()
    axes = axes_of(fig)
    assert len(axes) == 3 and [len(ax.lines) for ax in axes] == [1, 2, 2]
    assert len(axes[1].lines[1].get_xdata()) == 6 and len(axes[2].lines[1].get_xdata()) == 5
    assert np.allclose(axes[2].lines[1].get_ydata(), 0, atol=1e-15)

    fig = g.figure_scale()
    axes = axes_of(fig)
    assert [ax.get_ylim() for ax in axes] == [(0, 100), (89.5, 92.5), (89.5, 92.5)]
    assert axes[2].get_box_aspect() == 0.3

    fig = g.figure_slopes()
    assert [ax.get_title() for ax in axes_of(fig)] == [
        "rising: slope = 2.0", "falling: slope = -2.0", "flat: slope = 0.0", "vertical: slope undefined"]

    fig = g.figure_chart_types()
    axes = axes_of(fig)
    assert len(axes[0].collections) == 1 and len(axes[2].patches) == 6 and len(axes[3].patches) == 6
    assert [p.get_height() for p in axes[3].patches] == [5, 29, 66, 83, 13, 4]

    fig = g.figure_function_graph()
    left, right = axes_of(fig)
    assert right.get_aspect() == 1.0 and len(data_lines(left)[0].get_xdata()) == 81

    fig = g.figure_transformations()
    for ax in axes_of(fig):
        before, after = data_lines(ax)
        assert before.get_linestyle() == "--" and after.get_label() == "after"


# ----------------------------------------------------------------------------- 3. CLI and side effects
def subprocess_env():
    env = {"OMP_NUM_THREADS": "4", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
    # Keep an explicitly configured writable cache in sandboxed test runs.
    if "MPLCONFIGDIR" in os.environ:
        env["MPLCONFIGDIR"] = os.environ["MPLCONFIGDIR"]
    return env


def run_cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True,
                          env=subprocess_env())


def test_cli_writes_every_figure_into_tmp_path_deterministically(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for out in (first, second):
        result = run_cli("figures", "--out", str(out))
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [f"wrote math1c_{n}.png" for n in g.FIGURES]
    for name in g.FIGURES:
        a, b = first / f"math1c_{name}.png", second / f"math1c_{name}.png"
        assert a.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert a.stat().st_size < 200_000
        assert a.read_bytes() == b.read_bytes(), f"{name} is not deterministic"
    assert sorted(p.name for p in first.iterdir()) == sorted(f"math1c_{n}.png" for n in g.FIGURES)


def test_tracked_figures_exist_small_and_referenced():
    referenced = set(re.findall(r"\]\(figures/(math1c_\w+\.png)\)", TEXT))
    expected = {f"math1c_{n}.png" for n in g.FIGURES}
    assert referenced == expected
    for name in expected:
        path = FIGDIR / name
        assert path.is_file() and 0 < path.stat().st_size < 200_000


def test_cli_experiment_writes_only_to_out_and_refuses_runs(tmp_path):
    result = run_cli("experiment", "--points", "5", "65", "--seeds", "0", "1", "--out", str(tmp_path / "e"))
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (tmp_path / "e").iterdir()) == ["gaps.png", "results.csv"]
    assert result.stdout.splitlines()[0] == "seeds: 0 1"
    refused = run_cli("experiment", "--out", str(ROOT / "runs/should_not_exist"))
    assert refused.returncode != 0 and "refusing" in refused.stderr
    assert not (ROOT / "runs/should_not_exist").exists()
    assert run_cli("figures", "--out", "runs/should_not_exist").returncode != 0


def test_cli_table_list_and_unknown_name():
    result = run_cli("table", "--list")
    assert result.stdout.split() == list(g.TABLES)
    assert run_cli("table", "no_such_table").returncode != 0


def test_import_has_no_disk_side_effects(tmp_path):
    reader_dir_existed = g.READER_DIR.exists()
    probe = ("import importlib.util, os, sys; "
             f"spec = importlib.util.spec_from_file_location('g', {str(SCRIPT)!r}); "
             "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
             "print(os.environ.get('MPLCONFIGDIR'), m.matplotlib.get_backend())")
    env = subprocess_env()
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, capture_output=True, text=True,
                            env=env)
    assert result.returncode == 0, result.stderr
    config, backend = result.stdout.strip().rsplit(" ", 1)
    assert config == str(env.get("MPLCONFIGDIR")) and backend.lower() == "agg"
    assert list(tmp_path.iterdir()) == []
    assert g.READER_DIR.exists() == reader_dir_existed
    assert "MPLCONFIGDIR" not in SCRIPT.read_text().split('"""', 2)[2]


# ----------------------------------------------------------------------------- 4. the lesson in step
def run_blocks():
    return [b for s in reader.split_sections(TEXT) for b in reader.run_blocks(s.text)]


def test_every_table_transcript_equals_the_cli():
    blocks = [b for b in run_blocks() if "graphing.py table " in b.command]
    names = [b.command.split()[-1] for b in blocks]
    assert sorted(names) == sorted(g.TABLES) and len(names) == len(set(names))
    for block, name in zip(blocks, names):
        result = run_cli("table", name)
        assert result.returncode == 0 and result.stderr == ""
        assert result.stdout == block.expected, name
        assert result.stdout == g.render_table(name)


def test_experiment_and_shell_transcripts_equal_a_fresh_run(tmp_path):
    blocks = run_blocks()
    experiments = [b for b in blocks if "graphing.py experiment" in b.command]
    assert len(experiments) == 2
    for k, block in enumerate(experiments):
        command = re.sub(r"--out \S+", f"--out {tmp_path / str(k)}", block.command.strip())
        assert "work/" not in command
        result = subprocess.run(command, shell=True, cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout == block.expected
    shell = [b for b in blocks if "python -c" in b.command]
    assert len(shell) == 2
    for block in shell:
        result = subprocess.run(["bash", "-c", block.command], cwd=ROOT, capture_output=True, text=True)
        assert result.stdout == block.expected


def snippets():
    """(name, source, expected output) for every Python fence, paired with the next table command."""
    fences = list(reader.fences(TEXT))
    pairs = []
    for i, fence in enumerate(fences):
        if fence.language != "python":
            continue
        follower = next(f for f in fences[i + 1:] if f.language == "bash")
        name = follower.body.split()[-1]
        output = next(f for f in fences[fences.index(follower) + 1:] if f.language == "text")
        assert "graphing.py table" in follower.body, "every snippet is followed by its table command"
        pairs.append((name, fence.body, output.body))
    return pairs


def describe(fig):
    out = []
    for ax in fig.axes:
        lines = [(np.round(np.asarray(ln.get_xdata(), float), 9).tolist(),
                  np.round(np.asarray(ln.get_ydata(), float), 9).tolist(), ln.get_label(), ln.get_linestyle())
                 for ln in ax.lines]
        out.append({"xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "title": ax.get_title(),
                    "scales": (ax.get_xscale(), ax.get_yscale()), "xlim": ax.get_xlim(), "ylim": ax.get_ylim(),
                    "lines": lines, "images": len(ax.images), "collections": len(ax.collections),
                    "patches": len(ax.patches), "texts": [t.get_text() for t in ax.texts]})
    return out


def test_snippet_count_and_names():
    names = [name for name, _, _ in snippets()]
    assert sorted(names) == sorted(g.TABLES)


@pytest.mark.parametrize("name,source,expected", snippets(), ids=[s[0] for s in snippets()])
def test_snippet_runs_as_written_prints_the_table_and_draws_the_module_figure(name, source, expected,
                                                                              tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(source, f"snippet_{name}", "exec"), namespace)
    assert buffer.getvalue() == expected == g.render_table(name)
    written = sorted(p.name for p in tmp_path.iterdir())
    if "fig" in namespace and name in g.FIGURES:
        assert written == [f"math1c_{name}.png"]
        assert describe(namespace["fig"]) == describe(g.FIGURES[name]())
    else:
        assert written == []


# ----------------------------------------------------------------------------- 5. lesson contract
def units():
    return re.split(r"^## C\.\d+ ", TEXT, flags=re.M)[1:]


def test_each_unit_has_every_teaching_part():
    parts = units()
    assert len(parts) == 24
    labels = ["**In plain words.**", "**Say it aloud.**", "**How to think.**", "**By hand.**",
              "**In Python, line by line.**", "**How to look at this figure.**", "**Common mistake.**",
              "**Check yourself.**"]
    for number, unit in enumerate(parts[:23], start=1):
        unit = unit.split("\n## ")[0]
        assert "> **Mental model:**" in unit, number
        for label in labels:
            assert label in unit or label.rstrip(".*") + ":" in unit, (number, label)
        assert "<details><summary>Worked solution" in unit, number
        assert "**[run here]**" in unit and "](figures/math1c_" in unit, number
    assert "<details><summary>Worked solution" in parts[23]


def test_reader_gate_starts_at_the_do_block_and_thread_audit_scores_100():
    sections = reader.split_sections(TEXT)
    index, prompt = reader.prediction_prompt(sections)
    assert "🔬 Do" in sections[index].title and prompt.startswith("Predict")
    audit = _load("thread_audit_math1c", ROOT / "code/research/thread_audit.py")
    result = audit.score_file(BOOK)
    assert result["status"] == "two-block" and result["score"] == 100, result["missing"]


def test_done_when_rejects_a_fresh_clone_and_the_author_reference(tmp_path):
    done = reader.done_command(reader.split_sections(TEXT), ROOT, "day0/math_foundations_1c_graphing")
    assert done and "replicate_seeds11-15.csv" in done
    (tmp_path / "runs/math_graphing_20261208/reference").mkdir(parents=True)
    for name in ("results.csv", "replicate_seeds11-15.csv"):
        source = ROOT / "runs/math_graphing_20261208/reference" / name
        (tmp_path / "runs/math_graphing_20261208/reference" / name).write_bytes(source.read_bytes())
    fresh = subprocess.run(["bash", "-c", done], cwd=tmp_path, capture_output=True, text=True)
    assert fresh.stdout.strip() != "ok"
    work = tmp_path / "work/day0/math_foundations_1c_graphing"
    for sub in ("experiment", "replicate", "code"):
        (work / sub).mkdir(parents=True)
    reference = (ROOT / "runs/math_graphing_20261208/reference/results.csv").read_bytes()
    (work / "experiment/results.csv").write_bytes(reference)
    (work / "replicate/results.csv").write_bytes(reference)  # a copy of the author's run
    (work / "code/math1c_heatmap.png").write_bytes(b"png")
    (work / "critique_prompt.txt").write_text("prompt")
    (work / "log.md").write_text("### Day 0: graphing 1C, how many samples a wave needs\nPrediction score: hit\n")
    copied = subprocess.run(["bash", "-c", done], cwd=tmp_path, capture_output=True, text=True)
    assert copied.stdout.strip() != "ok"
    rows = g.experiment_rows([5, 65], [21, 22])
    (work / "replicate/results.csv").write_text("points,seed,phase,gap,bound\n" + "".join(
        f"{r['points']},{r['seed']},{r['phase']:.10f},{r['gap']:.10f},{r['bound']:.10f}\n" for r in rows))
    own = subprocess.run(["bash", "-c", done], cwd=tmp_path, capture_output=True, text=True)
    assert own.stdout.strip() == "ok"
