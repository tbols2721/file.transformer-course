"""Build prereq/STUDY_GUIDE.md: the way through the prerequisite course in this repository, start to end.

The page has a fixed part (how to set up, how to study one lesson, what to do when stuck) and a generated part:
every lesson that carries the step-by-step layer, in study order, with its notebook, its moving pictures and
its size, read from the lesson files, notebooks/prereq_steps/ and the pages under prereq/viz/pages/.

    .venv/bin/python code/prereq_steps/make_study_guide.py            # write the page
    .venv/bin/python code/prereq_steps/make_study_guide.py --check    # exit 1 if it is out of date
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_viz_index  # noqa: E402
import pq_checks  # noqa: E402

PREREQ = ROOT / "prereq"
GUIDE = PREREQ / "STUDY_GUIDE.md"
NOTEBOOKS = ROOT / "notebooks" / "prereq_steps"

# The stages, in study order. Each: (heading, identifiers, what the stage is for, assessment file or None).
STAGES = [
    ("Stage 0: the Python you need before lesson 001", ["000"],
     "One page. The early lessons use small pieces of Python before Stage 4 teaches the language properly; this page "
     "teaches each of those pieces first. Read it even if you have programmed before: it fixes the vocabulary the "
     "lessons use.", None),
    ("Stage 1: foundations (001 to 008)", [f"{n:03d}" for n in range(1, 9)],
     "Arithmetic done exactly: place value, signs, fractions, ratios and units, powers, equations, and the straight "
     "line. Nothing later works if these are shaky, so do every hand calculation.", "assessments/01_foundations.md"),
    ("Stage 2: algebra and reasoning (009 to 020)", [f"{n:03d}" for n in range(9, 21)],
     "Sets and logic, proof, polynomials, systems of equations, quadratics, exponentials and logarithms, sums, "
     "geometry, trigonometry, complex numbers, counting, and how the cost of an algorithm grows.",
     "assessments/02_algebra_core.md"),
    ("Stage 3: linear algebra (021 to 030)", [f"{n:03d}" for n in range(21, 31)],
     "Vectors, dot products and projections, matrices as maps, elimination, bases and rank, determinants and "
     "eigenvalues, least squares, the singular value decomposition, principal components, and tensors with their "
     "shapes.", "assessments/03_linear_algebra.md"),
    ("Stage 4: Python from first principles (031 to 036)", [f"{n:03d}" for n in range(31, 37)],
     "The language itself, slowly: values and names, control flow, collections and copying, functions, errors and "
     "tests, files. You may read these six any time after Stage 1; they do not depend on Stages 2 and 3.",
     "assessments/04_python_core.md"),
    ("Stage 5: calculus (037 to 050)", [f"{n:03d}" for n in range(37, 51)],
     "**You have reached calculus.** Fourteen lessons: limits of sequences and of functions, the derivative as a "
     "local linear map, the rules, the elementary functions, Taylor's theorem, the integral as a limit of sums, the "
     "fundamental theorem, then several variables: gradients and Jacobians, the chain rule and reverse mode (the "
     "mathematics of backpropagation), Hessians, convexity and gradient descent, constraints, and differential "
     "equations.", "assessments/05_calculus_core.md"),
    ("Stage 6: probability (051 to 058)", [f"{n:03d}" for n in range(51, 59)],
     "Sample spaces, conditioning and Bayes' rule, random variables, expectation, variance and covariance, the "
     "standard families of distributions, densities, and the laws of large numbers with the central limit theorem.",
     "assessments/06_probability_core.md"),
    ("Stage 7: scientific Python (059 to 064)", [f"{n:03d}" for n in range(59, 65)],
     "Iterators and batching, classes, how an array is stored, broadcasting, floating-point rounding, and NumPy's "
     "types and ownership rules.", "assessments/07_scientific_python.md"),
    ("Stage 8: deeper linear algebra, first half (065 to 071)", [f"{n:03d}" for n in range(65, 72)],
     "The numerical side: determinants from first principles, complex roots, Householder QR, pivoting and backward "
     "error, perturbation of singular values, a numerical SVD, and PCA with honest uncertainty.", None),
    ("Stage 9: information and learning (072 to 074)", ["072", "073", "074"],
     "Entropy, cross-entropy and KL divergence; a numerically stable softmax and log loss; and what can be promised "
     "about a model chosen from a finite set of hypotheses.", None),
    ("Stage 10: deeper linear algebra, second half (075 to 079)", [f"{n:03d}" for n in range(75, 80)],
     "Complex inner products and eigenpairs, power and Rayleigh-quotient iteration, the Schur factorization, the QR "
     "eigenvalue iteration, and polynomial roots with Newton's method.", None),
    ("Stage 11: classical machine learning (ML01 to ML04)", [f"ML{n:02d}" for n in range(1, 5)],
     "Supervised tasks, risk and data splits; linear regression by QR; features and preprocessing that are fitted on "
     "training data only; regularization and capacity.", None),
    ("Stage 12: neural networks from scratch (NN01 to NN14)", [f"NN{n:02d}" for n in range(1, 15)],
     "A neuron, backpropagation, building and testing a network, gradient audits, a scalar autodiff engine, "
     "array reverse mode, minibatches, initialization, deep dense networks, regularization, normalization, residual "
     "connections, convolutions, and sequence networks.", None),
    ("Stage 13: six papers rebuilt (DOC01 to DOC06)", [f"DOC{n:02d}" for n in range(1, 7)],
     "Each of these takes one published document and rebuilds its central result in code you can run: automatic "
     "differentiation, Adam, the Transformer, backpropagation, initialization, and the perceptron.", None),
    ("Stage 14: the agent harness (H001 to H004)", [f"H{n:03d}" for n in range(1, 5)],
     "A separate, shorter track about the software around a model: state machines and tools, persistence and "
     "retries, commands and processes, and real model calls. It uses lessons 008 to 010 and the Python of Stage 4; "
     "the Prerequisites section of each of its lessons names exactly what it needs.", None),
]

# Said after "End of the stage" where the assessment does not cover the whole stage, or where the stage has a second one.
# Each range was read from the assessment's own first paragraph on 2026-12-09.
AFTER_ASSESSMENT = {
    "assessments/01_foundations.md":
        " Then take the spoken assessment, [01 language](assessments/01_language.md): fifteen prompts to answer aloud. "
        "It has no separate solutions file; its worked explanations are in the same file, under the prompts, so cover "
        "them until you have answered.",
    "assessments/05_calculus_core.md":
        " This assessment covers lessons 037 to 046. Lessons 047 to 050 have no assessment; their checkpoints are the test.",
    "assessments/07_scientific_python.md":
        " This assessment covers lessons 059 to 062. Lessons 063 and 064 have no assessment; their checkpoints are the test.",
}

HEAD = """# Study guide: the prerequisite course, from the first lesson to the last

<!-- Generated by code/prereq_steps/make_study_guide.py. Do not edit by hand; run the script. -->

This page is the way in. It tells you how to set up once, how to study one lesson so that you can do the
mathematics by hand, say it aloud, run it in Python and see it move, and in which order to take the
{n_lessons} lessons. Everything it names is in this repository and every command on it was run here.

The course starts at arithmetic and reaches calculus at lesson 037. It then goes on through probability,
numerical linear algebra, information theory, classical machine learning and neural networks built from
nothing. Across the {n_lessons} lessons there are {n_parts} step-by-step parts, {n_snippets} short Python
programs whose printed output is checked by machine, {n_figures} figures, {n_notebooks} notebooks, and
{n_viz} moving pictures.

[START_HERE.md](START_HERE.md) is the start page of the original author copy. It is kept as it was written,
and some of what it says does not hold in this repository; the last section of this page lists the differences.

## Set up once

You need a terminal, the repository's Python environment, paper and a pen. Run every command from the
repository root (the folder that contains `prereq/`, `code/` and `tutorial/`).

Lesson 001 has you change into the course folder (`cd prereq`), to teach what a current folder is, and it gives
its own commands for that folder. The commands on this page are written for the repository root. If one of them
answers `No such file or directory`, type `pwd`: you are probably in `prereq/`, and `cd ..` takes you back.

1. Check the interpreter. It should print `Python 3.13.5`.

   ```bash
   .venv/bin/python --version
   ```

2. Check that the lessons' programs run on your machine. This reruns the {first_snippets} programs of lesson 001
   and compares what they print with what the lesson shows. It should print a line that starts with `ok`.

   ```bash
   .venv/bin/python code/prereq_steps/common.py prereq/lessons/01_foundations/001_learning_and_running_python.md
   ```

3. Start Python by itself, to try one line at a time. You get the prompt `>>>`. Leave it with `exit()`.

   ```bash
   .venv/bin/python
   ```

4. Open the notebooks (one per lesson). The [notebook index](../notebooks/prereq_steps/README.md) says how they
   are built and how to keep your changes. `OMP_NUM_THREADS=4` at the start of a command limits the numerical
   libraries to four threads for that one command; the commands of this course carry it wherever it matters.

   ```bash
   OMP_NUM_THREADS=4 .venv/bin/jupyter lab notebooks/prereq_steps/
   ```

   This command does not come back to the shell prompt: JupyterLab runs in that terminal for as long as you use
   the notebooks, and a browser tab opens. Leave that terminal alone and open a second terminal in the
   repository root for every other command. To stop JupyterLab, click in its terminal and press `Ctrl+C` twice.

5. Open the [moving pictures](viz/index.html) in a browser. No server is needed. The [README of the moving
   pictures](viz/README.md) says what the three-dimensional ones need.

   ```bash
   xdg-open prereq/viz/index.html        # Linux; on macOS use: open prereq/viz/index.html
   ```

Keep your own files (programs you write, notes, your log of mistakes) under `work/`, for example
`work/prereq/039/`. That folder is yours; nothing in this repository writes there.

## How to study one lesson

A lesson has sections of original text. After each one comes a part headed `### Step by step: …` that takes
the same idea slowly. Work through a lesson in this order. The names in bold are the labels you will see in
the lesson.

**How to recognise a checked program.** The lessons speak of "the block marked `run:`" and "the block marked
`out:`". Those marks are lines in the lesson's file, such as `<!-- run:001-05 -->` above a program and
`<!-- out:001-05 -->` above what it printed. A viewer that shows the lesson formatted (GitHub's page, the
preview of an editor) hides such lines. There, a checked program is a block of Python with a block of plain
output directly under it. The number in the mark (`001-05`: lesson 001, fifth program) is the name the checker
uses; to find a program by its number, open the lesson as plain text and search for the number.

1. **Read the top.** "Prerequisites" names the earlier lessons this one stands on. If you cannot do what they
   taught, go back first. "Learning goals" says what you will be able to do at the end.
2. **Read one section of original text**, once, without stopping at what you do not follow yet.
3. **Go through its step-by-step part.** For each idea:
   - **Say it aloud.** Read the line out loud, in the words given. If you cannot say a formula, you cannot yet
     think with it.
   - **How to think about it.** These are the questions to ask, in order, before any calculation. Answer each
     in your own words before you read the answer.
   - **By hand, every step.** Cover the page below the problem statement and do the calculation on paper. Then
     compare line by line. Where your step differs, find out why before you go on.
   - **In Python, line by line.** Before you run the program, write down what you expect it to print. Then type
     it into a practice file of your own (typing teaches more than pasting) and run the file, or run the
     matching cell of the notebook, and compare with the output printed in the lesson. The page 000 and lesson
     001 both show how to make and run a practice file. Run as a file, a program prints exactly what the lesson
     shows; where a lesson's output depends on the machine, a paragraph headed **On another machine.** says so.
     Typed line by line at the `>>>` prompt, the same program can show extra lines, because the prompt also
     displays the value of each expression.
   - **Picture.** Look at what the sentence tells you to look at first. If the idea has a **Moving picture.**
     paragraph, open that page now: press Next through its steps, answer its "Predict first" questions before
     you move a slider, and run its Python check.
   - **Common mistake.** Do the wrong calculation once on purpose and see what it gives. Then you will
     recognise it.
   - **Why a researcher cares.** Follow the pointer into the main program at least once per lesson.
4. **Open the lesson's notebook** (linked from the lesson's "Notebook" section and from the table below).
   Change one number in a cell, predict the new output, run it. Do the "Try it" exercises at the end.
5. **Do "Exercises"** on paper without looking back. Only then read "Worked solutions".
6. **Do "More practice, fully worked".** Several problems, from routine to hard, each solved in full below its
   statement. Cover the solution first.
7. **Pass the "Checkpoint".** It says what you must be able to do without help. If you cannot, the lesson is not
   finished; repeat the part that failed, with new numbers.
8. **Close the lesson with "Say it in one minute"** (under "Thinking like a researcher"): explain the whole
   lesson aloud in a minute, with no notes. Write in your log what you got wrong today and how you will catch
   it next time.

This is the order to work in. It is not the order of the sections in the file: there, "Exercises", "Worked
solutions" and "Checkpoint" come first, then "Thinking like a researcher", and "More practice, fully worked"
and "Notebook" sit near the end. So you will scroll down for steps 4 and 6 and back up for steps 7 and 8.
"Thinking like a researcher" also holds "A small investigation": do it after the checkpoint, and write its
prediction before you run anything.

A few lessons lack one of these sections (the page 000 is a reference page with no exercises; two of the
machine-learning lessons have no "Checkpoint"). Use what the lesson has, in this order.

At the end of a stage, take its assessment where the table names one. The seven numbered assessments have
worked solutions in a separate file; look at them only after you have written your own.

### When you are stuck

- A symbol you cannot read: [references/NOTATION.md](references/NOTATION.md) and the **Say it aloud** lines.
- A word used before you learned it: the lesson's "Prerequisites", then
  [references/LANGUAGE_AND_MENTAL_MODELS.md](references/LANGUAGE_AND_MENTAL_MODELS.md).
- A piece of Python you have not met: [Python for the step-by-step layer](references/000_python_for_the_step_by_step_layer.md).
- Your program prints something else: compare character by character with the lesson's program, then run the
  checker on the lesson (step 2 of "Set up once", with that lesson's path). If the checker prints `ok`, the
  difference is in what you typed.
- A hand calculation that does not match: redo it with exact fractions (`from fractions import Fraction`), one
  step per line, and find the first line that differs.
- Do not treat a program that runs as proof that the mathematics is right, or a syntax error as proof that you
  do not understand the mathematics. They are separate checks.

There is no deadline in this course. A lesson is finished when its checkpoint is passed, however long that takes.

## The path

In each table: **parts** is the number of step-by-step parts in the lesson, and **programs** is the number of
short Python programs in it whose output is checked. The notebook link opens the stored notebook; the moving
pictures open in a browser.

"""

TAIL = """## How the course checks itself

- `.venv/bin/python code/prereq_steps/common.py <lesson path>` reruns every program of one lesson and compares
  the output exactly; with no path it checks all {n_lessons} lessons. It also checks that every original line
  of the lesson is still there, that every figure the lesson shows exists, and that the lesson's notebook is in
  step with its source and was executed without an error.
- `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/prereq_steps -q -p no:cacheprovider` runs the same checks
  as tests, together with the tests of the moving pictures and of this page.
- Every lesson was read from the first line to the last by an outside model, and each finding was checked before
  anything was changed. The records are in `runs/prereq_steps_20261208/`.

## What the original start page says that does not hold here

| [START_HERE.md](START_HERE.md) says | In this repository |
|---|---|
| Start reading in the interactive textbook, `textbook/index.html` | That generated file is not part of a fresh checkout. Read the Markdown lessons: the step-by-step layer, the notebooks and the moving pictures exist only there. |
| `cd` into the author's own folder, then `uv run --offline python` | Stay in the repository root and use `.venv/bin/python`. |
| Python 3.14 | The environment here is CPython 3.13.5, and the outputs printed in the step-by-step layer were recorded with it, as [Python for the step-by-step layer](references/000_python_for_the_step_by_step_layer.md) states. [README.md](README.md#run-here) has the details. |
| Check a lesson with `tools/check_course.py` | That checker belongs to the author copy and does not know the step-by-step layer. Use `code/prereq_steps/common.py`, as above. |
| 79 main lessons | 79 main lessons, the page 000, and 28 more from the machine-learning, neural-network, document and harness tracks: {n_lessons} in all carry the step-by-step layer. |

Some links inside the original text of the lessons point to folders of the author copy that were not imported;
[README.md](README.md) says which. Nothing in the step-by-step layer depends on them.
"""


def lesson_title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return re.sub(r"^(?:[A-Z]{0,3}\d{2,3})[ :.-]+", "", line[2:].strip())      # the table has the number in its own column
    raise SystemExit(f"{path}: no title")


def gallery_pages() -> list[dict]:
    """The moving pictures that the gallery lists (prereq/viz/pages/manifest.js, built by make_viz_index.py)."""
    text = make_viz_index.MANIFEST.read_text(encoding="utf-8")
    return json.loads(text.split("window.VIZ_PAGES = ", 1)[1].rsplit(";", 1)[0])


def lesson_rows() -> dict[str, dict]:
    """For each lesson identifier: path, title, counts, notebook, moving pictures."""
    viz: dict[str, list[dict]] = {}
    for page in gallery_pages():
        viz.setdefault(page["lesson"], []).append(page)
    rows = {}
    for path in pq_checks.enhanced_lessons():
        ident = pq_checks.lesson_number(path)
        text = path.read_text(encoding="utf-8")
        books = sorted(NOTEBOOKS.glob(f"pq{ident}_*.ipynb"))
        rows[ident] = {
            "path": path, "title": lesson_title(path),
            "parts": len(re.findall(r"^### Step by step", text, re.M)),
            "snippets": len(re.findall(r"^<!-- run:[^ ]+ -->", text, re.M)),
            "figures": len(set(pq_checks.figure_links(path))),
            "notebook": books[0] if len(books) == 1 else None, "viz": viz.get(ident, []),
        }
    return rows


def rel(path: Path) -> str:
    """A link target relative to prereq/."""
    import os
    return os.path.relpath(path, PREREQ).replace(os.sep, "/")


def render() -> str:
    rows = lesson_rows()
    listed = [i for _, ids, _, _ in STAGES for i in ids]
    missing, extra = sorted(set(rows) - set(listed)), sorted(set(listed) - set(rows))
    if missing or extra or len(listed) != len(set(listed)):
        raise SystemExit(f"STAGES does not match the lessons: not placed {missing}; placed but absent {extra}")
    totals = {
        "n_lessons": len(rows), "n_parts": sum(r["parts"] for r in rows.values()),
        "n_snippets": f'{sum(r["snippets"] for r in rows.values()):,}', "n_figures": sum(r["figures"] for r in rows.values()),
        "n_notebooks": sum(1 for r in rows.values() if r["notebook"]), "n_viz": sum(len(r["viz"]) for r in rows.values()),
        "first_snippets": rows["001"]["snippets"],
    }
    out = [HEAD.format(**totals)]
    for heading, ids, lead, assessment in STAGES:
        out.append(f"### {heading}\n\n{lead}\n\n| Lesson | Title | Notebook | Moving pictures | Parts | Programs |\n|---|---|---|---|---:|---:|\n")
        for ident in ids:
            r = rows[ident]
            book = f"[notebook]({rel(r['notebook'])})" if r["notebook"] else "none"
            pics = "<br>".join(f"[{p['title']}](viz/pages/{p['file']})" + (" (3D)" if p["kind"] == "3d" else "") for p in r["viz"]) or "—"
            out.append(f"| {ident} | [{r['title']}]({rel(r['path'])}) | {book} | {pics} | {r['parts']} | {r['snippets']} |\n")
        if assessment:
            solutions = assessment.replace(".md", "_solutions.md")
            out.append(f"\n**End of the stage.** Take the [assessment]({assessment}) on paper, then compare with its "
                       f"[worked solutions]({solutions}).{AFTER_ASSESSMENT.get(assessment, '')}\n")
        if ids[-1] == "050":
            out.append("\n**Calculus is done.** You can now read a derivative as a linear map, compute gradients of "
                       "functions of many variables by the chain rule in reverse, and say when gradient descent "
                       "converges. That is the mathematics the main program's chapters on backpropagation and "
                       "optimization use.\n")
        out.append("\n")
    out.append(TAIL.format(**totals))
    return "".join(out)


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        if not GUIDE.exists() or GUIDE.read_text(encoding="utf-8") != text:
            print("prereq/STUDY_GUIDE.md is out of date; run code/prereq_steps/make_study_guide.py")
            return 1
        print("study guide is current")
        return 0
    GUIDE.write_text(text, encoding="utf-8")
    print(f"wrote {GUIDE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
