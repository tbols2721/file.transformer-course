# The prerequisite course: what it is, and what to do

This is the mathematics and Python course that stands behind this repository's main program on *Attention Is All You Need*. It starts at arithmetic and reaches calculus at lesson 037. It then goes on through probability, numerical linear algebra, information theory, classical machine learning, neural networks built from nothing, and six papers rebuilt in code. It is written so that you can learn each idea, practise it by hand, say it aloud, run it in Python and see it move.

**If you read only one line:** open the [study guide](STUDY_GUIDE.md), do "Set up once", and begin Stage 0. The rest of this page tells you everything around that: what to do in your first session, what to do in every session, where each thing is, how to check yourself, and what has and has not been verified.

## Contents

- [What the course contains](#what-the-course-contains)
- [Your first session](#your-first-session)
- [What to do in every session](#what-to-do-in-every-session)
- [The order: fifteen stages](#the-order-fifteen-stages)
- [Which stages you need](#which-stages-you-need)
- [What you have for each lesson, and how to open it](#what-you-have-for-each-lesson-and-how-to-open-it)
- [Where your own work goes](#where-your-own-work-goes)
- [How to know that you are done](#how-to-know-that-you-are-done)
- [When you are stuck](#when-you-are-stuck)
- [If you are testing the course](#if-you-are-testing-the-course)
- [Using an AI mentor with this course](#using-an-ai-mentor-with-this-course)
- [Every command in one place](#every-command-in-one-place)
- [What has been checked, and what has not](#what-has-been-checked-and-what-has-not)
- [What does not apply in this repository](#what-does-not-apply-in-this-repository)
- [Folder map](#folder-map)
- [The step-by-step layer](#the-step-by-step-layer)
- [Run here](#run-here)
- [Main tutorial → companion](#main-tutorial--companion)
- [Companion → main program](#companion--main-program)
- [Provenance](#provenance)

## What the course contains

| What | How many | Where |
|---|---:|---|
| Lessons with the step-by-step layer | 108 | `lessons/`, `research/`, `documents/`, `harness/lessons/`, and the page `references/000_…` |
| Step-by-step parts inside them | 922 | headed `### Step by step: …` in each lesson |
| Short Python programs whose printed output is rerun and compared by machine | 2,643 | inside the lessons, most of them under **In Python, line by line** |
| Figures | 752 | `figures/`, shown inside the lessons |
| Notebooks, one per lesson | 108 | [`../notebooks/prereq_steps/`](../notebooks/prereq_steps/README.md) |
| Moving pictures (interactive pages; 4 of them in 3D) | 87 | [`viz/index.html`](viz/index.html) |
| Stage assessments with worked solutions | 7 | [`assessments/`](assessments) |

The counts are those of 2026-12-09. The second paragraph of the [study guide](STUDY_GUIDE.md) is written by a program from the lessons themselves, and a test fails when it is out of date; if that paragraph and this table differ, the study guide is right.

You do not need to finish this course before you start the main program. [Which stages you need](#which-stages-you-need) says how the two fit together.

## Your first session

Do these in order. Each step says what you should see. Run every command from the repository root, the folder that contains `prereq/`, `code/` and `tutorial/`.

One thing to know before lesson 001: that lesson has you change into the course folder (`cd prereq`), to teach what a current folder is, and it gives its own commands for that folder. The commands on this page are written for the repository root. If one of them answers `No such file or directory`, type `pwd`: you are probably in `prereq/`, and `cd ..` takes you back.

1. **Open a terminal in the repository root** and check where you are. The last part of the answer should be `file.transformer`.

   ```bash
   pwd
   ```

2. **Check the interpreter.** It should print `Python 3.13.5`.

   ```bash
   .venv/bin/python --version
   ```

3. **Check that the lessons' programs run on your machine.** This reruns the 19 programs of lesson 001 and compares what they print with what the lesson shows.

   ```bash
   .venv/bin/python code/prereq_steps/common.py prereq/lessons/01_foundations/001_learning_and_running_python.md
   ```

   You should see these two lines:

   ```text
   ok   prereq/lessons/01_foundations/001_learning_and_running_python.md  (19 snippets)
   1 lessons checked; 0 with problems
   ```

   The number in brackets is the count of programs in the lesson (19 on 2026-12-09). If a later repair has added one you will see a larger number; what matters is `ok` and `0 with problems`.

4. **Make a place for your own work.** Nothing in this repository writes there; it is yours.

   ```bash
   mkdir -p work/prereq/000
   ```

   Start a log beside that folder: the file `work/prereq/log.md` (it sits in `work/prereq/`, next to the folder `000`). Make it with any plain-text editor; the page 000 shows how to save a file from an editor. One dated entry per session is enough.

5. **Read "How to study one lesson"** in the [study guide](STUDY_GUIDE.md#how-to-study-one-lesson). It takes about ten minutes and it is the method for the whole course.

6. **Open the first page and its notebook side by side.** The first page is [Python for the step-by-step layer](references/000_python_for_the_step_by_step_layer.md). Read the lessons in a viewer that shows formulas (they are written between dollar signs): GitHub's web view does, and so does the Markdown preview of Visual Studio Code. Open the notebooks with

   ```bash
   OMP_NUM_THREADS=4 .venv/bin/jupyter lab notebooks/prereq_steps/
   ```

   `OMP_NUM_THREADS=4` limits the numerical libraries to four threads for that one command. The command does not come back to the shell prompt: JupyterLab runs in that terminal for as long as you use the notebooks, and a browser tab opens. Leave that terminal alone and **open a second terminal in the repository root** for the next step and for every later command. To stop JupyterLab, click in its terminal and press `Ctrl+C` twice.

7. **Look at one moving picture**, so that you know what they are before a lesson sends you to one. No server is needed.

   ```bash
   xdg-open prereq/viz/index.html        # Linux; on macOS use: open prereq/viz/index.html
   ```

8. **Work through the first two or three parts of page 000**, by the method of step 5.

9. **Close the session in your log**: what you got wrong today, and three questions that you will answer tomorrow without opening the lesson.

## What to do in every session

The main program's rhythm is one block of 30 to 90 minutes a day ([MENTOR.md](../MENTOR.md)). The same works here. There is no deadline: a lesson is finished when its checkpoint is passed, however many sessions that takes.

**Start (about five minutes).** Answer yesterday's three questions on paper, without the lesson. Check them. Anything you missed goes into the log as a mistake to catch.

**Main block.** Take the next step-by-step part of your lesson. For each idea in it, do what the label says and write down what the last column asks for.

| Label in the lesson | What you do | What goes on your paper or in your log |
|---|---|---|
| **Say it aloud.** | Read the line out loud, in the words given | nothing; but do not skip it. If you cannot say a formula, you cannot yet think with it |
| **How to think about it.** | Answer each question in your own words before you read the answer | your answers |
| **By hand, every step.** | Cover the page below the problem and do the calculation yourself. Then compare line by line | your calculation, and the first line where it differs |
| **In Python, line by line.** | Write down what you expect the program to print. Then type it into a practice file of your own (typing teaches more than pasting) and run the file, or run the matching cell of the notebook. The page 000 and lesson 001 show how to make and run a practice file | your prediction, then what it printed |
| **Picture.** and **Moving picture.** | Look at what the sentence tells you to look at first. On a moving picture, press Next through the steps and answer each "Predict first" question before you move a slider | your predictions |
| **Common mistake.** | Do the wrong calculation once, on purpose, and see what it gives | the wrong result, so that you recognise it later |
| **Why a researcher cares.** | Follow the pointer into the main program at least once per lesson | one sentence: where this idea is used |

**How to recognise a checked program.** The lessons speak of "the block marked `run:`" and "the block marked `out:`". Those marks are lines in the lesson's file, such as `<!-- run:001-05 -->` above a program and `<!-- out:001-05 -->` above what it printed. A viewer that shows the lesson formatted (GitHub's page, the preview of an editor) hides such lines. There, a checked program is a block of Python with a block of plain output directly under it. Run as a file, the program prints exactly that output; typed line by line at Python's `>>>` prompt it can show extra lines, because the prompt also displays the value of each expression. The number in the mark (`001-05`: lesson 001, fifth program) is the name the checker uses; to find a program by its number, open the lesson as plain text and search for the number.

**After the last part of a lesson**, in this order: the notebook's "Try it" exercises; "Exercises" on paper, then "Worked solutions"; "More practice, fully worked" with each solution covered; the "Checkpoint"; "A small investigation", with its prediction written before you run anything; and "Say it in one minute" aloud, with no notes. This is the order to work in, not the order of the sections in the file: there, "More practice, fully worked" and "Notebook" sit near the end, after "Checkpoint" and "Thinking like a researcher" (which holds the investigation and the one-minute summary). So you will scroll down and back up.

**End (about five minutes).** Write in the log what you got wrong and how you will catch it next time. Write three questions for tomorrow.

The full version of this method, with what to do when a lesson lacks one of these sections, is in the [study guide](STUDY_GUIDE.md#how-to-study-one-lesson). The reasons behind it are in [references/STUDY_METHOD.md](references/STUDY_METHOD.md).

## The order: fifteen stages

Take the stages in this order. The [study guide](STUDY_GUIDE.md#the-path) lists every lesson of every stage with its notebook and its moving pictures.

| Stage | Lessons | What you learn | How many | At the end |
|---:|---|---|---:|---|
| 0 | 000 | The Python that the early lessons use before Stage 4 teaches the language | 1 | — |
| 1 | 001 to 008 | Arithmetic done exactly: place value, signs, fractions, ratios and units, powers, equations, the straight line | 8 | [assessment 01](assessments/01_foundations.md), and the spoken one, [01 language](assessments/01_language.md) |
| 2 | 009 to 020 | Sets and logic, proof, polynomials, systems of equations, quadratics, exponentials and logarithms, sums, geometry, trigonometry, complex numbers, counting, how the cost of an algorithm grows | 12 | [assessment 02](assessments/02_algebra_core.md) |
| 3 | 021 to 030 | Vectors, projections, matrices as maps, elimination, bases and rank, determinants and eigenvalues, least squares, the singular value decomposition, principal components, tensors and their shapes | 10 | [assessment 03](assessments/03_linear_algebra.md) |
| 4 | 031 to 036 | Python from first principles: values and names, control flow, collections and copying, functions, errors and tests, files | 6 | [assessment 04](assessments/04_python_core.md) |
| 5 | 037 to 050 | **Calculus.** Limits, the derivative as a local linear map, the rules, Taylor's theorem, the integral as a limit of sums, the fundamental theorem, gradients and Jacobians, the chain rule and reverse mode (the mathematics of backpropagation), Hessians, convexity and gradient descent, constraints, differential equations | 14 | [assessment 05](assessments/05_calculus_core.md), which covers 037 to 046 |
| 6 | 051 to 058 | Probability: sample spaces, conditioning and Bayes' rule, random variables, expectation, variance and covariance, the standard distributions, densities, the laws of large numbers and the central limit theorem | 8 | [assessment 06](assessments/06_probability_core.md) |
| 7 | 059 to 064 | Scientific Python: iterators and batching, classes, how an array is stored, broadcasting, floating-point rounding, NumPy's types and ownership rules | 6 | [assessment 07](assessments/07_scientific_python.md), which covers 059 to 062 |
| 8 | 065 to 071 | Numerical linear algebra: determinants from first principles, complex roots, Householder QR, pivoting and backward error, perturbation of singular values, a numerical SVD, PCA with honest uncertainty | 7 | — |
| 9 | 072 to 074 | Entropy, cross-entropy and KL divergence; a stable softmax and log loss; what can be promised about a model chosen from a finite set | 3 | — |
| 10 | 075 to 079 | Complex inner products and eigenpairs, power and Rayleigh-quotient iteration, the Schur factorization, the QR eigenvalue iteration, polynomial roots with Newton's method | 5 | — |
| 11 | ML01 to ML04 | Classical machine learning: risk and data splits, linear regression by QR, preprocessing fitted on training data only, regularization and capacity | 4 | — |
| 12 | NN01 to NN14 | Neural networks from scratch: a neuron, backpropagation, gradient audits, an autodiff engine, minibatches, initialization, deep networks, regularization, normalization, residual connections, convolutions, sequence networks | 14 | — |
| 13 | DOC01 to DOC06 | Six papers rebuilt in code you can run: automatic differentiation, Adam, the Transformer, backpropagation, initialization, the perceptron | 6 | — |
| 14 | H001 to H004 | The software around a model: state machines and tools, persistence and retries, commands and processes, real model calls | 4 | — |

Take each assessment on paper with the lessons closed. Only then open its worked solutions (the file with the same name and `_solutions`). The spoken assessment of Stage 1 has no such file: its worked explanations are in the same file, under the prompts, so cover them until you have answered. Where an assessment stops before the end of its stage (05 and 07), the checkpoints of the remaining lessons are the test. The pass marks, and what to study again when you are below one, are in the diagnostic addendum (local/historical artifact omitted).

## Which stages you need

- **Starting from zero.** Stages 0 to 7, in order. That is 65 lessons, and it takes you through calculus, probability and the Python that numerical work needs. Stage 4 does not depend on Stages 2 and 3, so you may read it any time after Stage 1 if you want more Python early.
- **After Stage 7.** Stages 8 to 13 go deeper. Each lesson's "Prerequisites" section, at its top, names exactly which earlier lessons it stands on; use that to choose your order.
- **Stage 14** is a separate, shorter track. Take it when the main program reaches agents and tools, or leave it.
- **You are in the main program and something moved too fast.** Find the chapter in the table [Main tutorial → companion](#main-tutorial--companion). It names the lessons that repair that gap. You do not have to read the whole course first.
- **You already know a stage.** Take its assessment first. If you pass it, go on. If you do not, the addendum above says which lessons to study.

## What you have for each lesson, and how to open it

| Thing | Where it is | How to open it | What it is for |
|---|---|---|---|
| The lesson | a Markdown file; the study guide links every one | a viewer that shows formulas | the explanation, the hand calculations, the programs with their output |
| Its notebook | `notebooks/prereq_steps/pq<lesson>_….ipynb` | `OMP_NUM_THREADS=4 .venv/bin/jupyter lab notebooks/prereq_steps/` | the lesson's examples as cells you can change; its pictures drawn from values you choose; "Try it" exercises |
| Its figures | `prereq/figures/<lesson>_….png` | they appear inside the lesson | still pictures; each is drawn by a script in `code/prereq_steps/figures/` that you can read and run |
| Its moving pictures | `prereq/viz/pages/<lesson>_….html` | `xdg-open prereq/viz/index.html`, or the **Moving picture.** link in the lesson | one idea built up step by step, with sliders, "Predict first" questions and a Python check |
| Practice inside the lesson | sections "Exercises", "Worked solutions", "More practice, fully worked", "A small investigation", "Checkpoint" | in the lesson | routine to hard problems, each solved in full |
| The stage assessment | [`assessments/`](assessments) | on paper, lessons closed | a test of the stage, with worked solutions (the table above says which lessons each one covers) |
| How to read a symbol | [references/NOTATION.md](references/NOTATION.md) | — | the symbols of Stage 1 and the first Python operators, with how to say each. Later lessons give the spoken form of their own symbols in their **Say it aloud.** lines |
| What a word means | [references/LANGUAGE_AND_MENTAL_MODELS.md](references/LANGUAGE_AND_MENTAL_MODELS.md) | — | the vocabulary, with a picture to hold in mind for each word |

Four of the moving pictures are three-dimensional. They use a drawing library (three.js) that the page loads from the internet each time it needs it, unless a copy has been saved in `viz/vendor/`; [viz/README.md](viz/README.md) says how. The two-dimensional pages need nothing.

Three smaller things belong to Stage 1 and are worth using there:

- **The worksheet.** [exercises/foundations.py](exercises/foundations.py) has 16 answers for you to fill in from paper calculations; [exercises/README.md](exercises/README.md) explains how. Check it with the command below. (The README there gives the command of the author copy; this is the one that works here.) Before you fill anything in it prints `Worksheet: 0 correct, 0 incorrect, 16 incomplete.`

  ```bash
  OMP_NUM_THREADS=4 .venv/bin/python -B prereq/tools/check_foundations.py
  ```

  The `-B` in these commands tells Python not to leave its cache folders (`__pycache__`) among the course's files; the programs print the same with or without it.

  The worksheet is a file of this repository, and git (the program that records every version of the repository's files) will list it as changed once you edit it. That is fine. If you ever want the empty worksheet back, this command, typed in the repository root, discards your answers and restores it: `git restore prereq/exercises/foundations.py`.

- **The calculator labs.** Four complete programs in [labs/foundations/](labs/foundations/README.md). Predict what each prints, run it, compare.

  ```bash
  OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/01_arithmetic.py
  ```

- **The projects.** [projects/](projects) holds ten larger exercises written for the author copy. Projects 02 and 05 were run here (the commands are under [Run here](#run-here)). Projects 06 to 10 depend in part on files that were not imported; read a project's README before you rely on it.

## Where your own work goes

- **Everything you write goes under `work/`**, for example `work/prereq/039/` for lesson 039. That folder is yours. No program or agent in this repository writes there, and git tracks what you keep in it as your private portfolio (work/README.md (local/historical artifact omitted)). One folder in it is different: `work/scratch/`, where the page 000 and lesson 001 have you put your practice file, is for throwaway work, and git ignores it (as it ignores sound recordings under a `speak/` folder). Move what you want to keep from `work/scratch/` into `work/prereq/`.
- **Keep one log**, `work/prereq/log.md`. A useful entry has: the date and the lesson; what you predicted; what happened; the exact step that was wrong; the corrected reasoning; three questions for next time. Keep the wrong prediction. It is the most useful line in the entry.
- **Do not edit the lessons.** If you want to change a program, type it into your own file. If you want to keep a changed notebook, save it under your folder with "Save As"; the [notebook index](../notebooks/prereq_steps/README.md) explains how the stored notebooks are built.

## How to know that you are done

**With a lesson**, when all of these are true:

1. You can do each hand calculation of the lesson on a blank sheet, with new numbers.
2. You can say each formula of the lesson aloud, in words.
3. For each program, you predicted the output before you ran it, and you can explain any difference.
4. You did the exercises before you read their solutions.
5. You pass the "Checkpoint" without help.
6. You can explain the whole lesson aloud in one minute, with no notes.

If one of them fails, the lesson is not finished. Repeat the part that failed, with new numbers.

**With a stage**, when you pass its assessment on paper with the lessons closed.

**With the course as a prerequisite**, when you can follow the main program's chapter without stopping at the mathematics. The table [Companion → main program](#companion--main-program) says which chapters each stage serves.

## When you are stuck

| What happened | What to do |
|---|---|
| You cannot read a symbol | [references/NOTATION.md](references/NOTATION.md), and the **Say it aloud** line next to it |
| A word is used before you learned it | the lesson's "Prerequisites", then [references/LANGUAGE_AND_MENTAL_MODELS.md](references/LANGUAGE_AND_MENTAL_MODELS.md) |
| A piece of Python you have not met | [Python for the step-by-step layer](references/000_python_for_the_step_by_step_layer.md) |
| Your program prints something else | compare it with the lesson's program character by character. Then run the checker on the lesson (step 3 of your first session, with that lesson's path). If the checker prints `ok`, the difference is in what you typed |
| A hand calculation does not match | redo it with exact fractions (`from fractions import Fraction`), one step per line, and find the first line that differs |
| An earlier idea has gone | go back to the lesson that taught it and do its "Checkpoint" again. Going back is part of the method |
| A sentence in the lesson looks wrong | it may be. See [What has been checked, and what has not](#what-has-been-checked-and-what-has-not). Test the claim with a small program, write down what you found, and ask the mentor |
| You have been stuck for twenty minutes | stop, write down exactly what you tried, and ask the mentor for a question, not for the answer |

A program that runs is not proof that the mathematics is right. A syntax error is not proof that you do not understand the mathematics. They are separate checks.

## If you are testing the course

**What was prepared for you (2026-12-09).** The page 000, lessons 001 to 010, the pages around them and the practice material of Stage 1 were gone through once more for this purpose: every command was typed from the folder the page names, every notebook was run, every lesson was read again by an outside model and repaired, and each repair was checked by another model. The record, with what was found, is `first_ten/README.md` (local/historical artifact omitted). No person has read these lessons yet. From lesson 011 on, the lessons have had two readings and no such round: expect more faults there, in particular a notebook cell that fails or draws a wrong title when you change a value it invites you to change. That is a fault of the notebook, not your mistake; log it as *wrong*.

You are its first human reader, so what you notice is the best evidence there is about this course. For each thing that stops you, write one entry in your log (`work/prereq/log.md`):

- **Where:** the lesson number and the heading of the part, for example "003, Step by step: adding signed numbers".
- **What:** the sentence, the line of code or the exercise, copied.
- **What you expected, and what happened.** For a command: what you typed, in which folder (`pwd`), and what it printed.
- **Which kind:** *wrong* (a number, a statement, a solution); *cannot be done* (a command, a link, a file); *lost* (a step is missing, or a word was not explained); or *slow* (correct, but it took far longer than it should).

Do not stop to repair anything yourself. Write the entry and go on, or go back one part if you are lost. At the end of a session, give the entries to the mentor:

> "Here are my notes on lessons 000 to 003, in `work/prereq/log.md`. Check each one against the lesson. Tell me which are faults of the lesson and which are my mistakes, and repair the faults."

A confirmed fault is repaired in the lesson, and the repair is recorded under `runs/`. An entry that turns out to be your mistake is just as useful: it shows where the lesson let you go wrong.

## Using an AI mentor with this course

Open Claude Code (or Codex) in this repository and say which lesson and which part you are on. The repository's standing instructions tell the model to act as your mentor ([MENTOR.md](../MENTOR.md)). Requests that work well:

- "I am on prereq lesson 039, the part 'Step by step: from an average rate to a rate at one point'. Here is my hand calculation. Find the first wrong step. Do not give me the answer."
- "Ask me the checkpoint questions of prereq lesson 024 one at a time and grade each answer."
- "I predicted that this program prints 0.3 and it printed 0.30000000000000004. Ask me questions until I can explain why."
- "Here is my log for this week. What am I getting wrong again and again?"
- "Give me three new problems like exercise 4 of lesson 043, with different numbers. Show the solutions only after I answer."
- "This sentence in lesson 052 looks wrong to me: … Check it, and tell me how you checked it."

Ask for a question or a check, not for the solution. The work that teaches you is the work that you do yourself.

## Every command in one place

All from the repository root.

```bash
# the interpreter, by itself (leave it with exit())
.venv/bin/python

# the notebooks
OMP_NUM_THREADS=4 .venv/bin/jupyter lab notebooks/prereq_steps/

# the moving pictures
xdg-open prereq/viz/index.html

# rerun the programs of one lesson and compare their output exactly
.venv/bin/python code/prereq_steps/common.py prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md

# the same for all 108 lessons (several minutes)
.venv/bin/python code/prereq_steps/common.py

# the Stage 1 worksheet and one calculator lab
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/tools/check_foundations.py
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/01_arithmetic.py

# the tests of the lessons, the notebooks, the study guide and the moving pictures (several minutes)
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/prereq_steps -q -p no:cacheprovider

# the tests of the moving pictures' calculations and pages, without a browser
node --test prereq/viz/test/

# rebuild the generated pages after a lesson changed (you do not need these to study)
.venv/bin/python code/prereq_steps/make_study_guide.py
.venv/bin/python code/prereq_steps/make_index.py
.venv/bin/python code/prereq_steps/make_viz_index.py
```

## What has been checked, and what has not

**Checked by machine, every time the tests run.**

- Every one of the 2,637 programs is rerun and its output compared, character for character, with what the lesson prints. Where an output depends on the machine, the lesson says so in a paragraph headed **On another machine.**
- Every original line of every lesson is still present. The step-by-step layer was added around the original text; nothing was removed.
- Every figure a lesson shows exists, and every notebook is in step with its source and ran without an error.
- Every moving picture: its calculations against values worked by hand, every step and every control without a browser, and its Python check against the output it shows.

**Read by outside models.** Each lesson was read from the first line to the last at least twice, each time by a model that had not read it before. Ten lessons drawn at random were read a third time, to measure what two readings leave behind. The page 000 and lessons 001 to 010 were then read once more, because they are where the first human reader starts. Every finding was checked against a calculation, a program or a source before anything was changed.

| Pass | Lessons read | Findings checked | Confirmed and repaired | Per lesson |
|---|---:|---:|---:|---:|
| First | 108 | see `neon_review/` (local/historical artifact omitted) | — | — |
| Second, by a different model | 108 | 1352 | 1334 confirmed, 17 partly, 1 rejected | 12.4 confirmed |
| Third, a sample drawn at random | 10 | 87 | 79 confirmed, 5 partly, 3 rejected | 7.9 confirmed |
| Before the first human reader: the page 000 and lessons 001 to 010 | 11 | 53 | 52 confirmed, 1 partly, 0 rejected | 4.7 confirmed |
| A check of those eleven repairs by a third model, which also read each notebook's source | 11 | 150 | 119 confirmed, 21 partly, 10 rejected | 10.8 confirmed |

Read that table plainly: **the third reading still found about 8 real faults in a lesson that had already been repaired twice.** The 87 entries are 58 numbered findings and 29 places where the reader said a beginner would get lost. Of the 58 numbered findings, 26 were statements that are false or too general and 11 were words used before they are defined; wrong numbers were rare (2). The other 98 lessons were not read a third time, so expect a similar number in each of them. The records are in `second_pass/` (local/historical artifact omitted) and `third_pass/` (local/historical artifact omitted).

The last two rows are the preparation for the first human reader (`first_ten/README.md` (local/historical artifact omitted)). They are not part of the sample: those eleven were chosen, not drawn. The last row found more than the row above it because that reader was the first to be given the notebooks: 49 of its 93 numbered findings were cells marked `# <- edit me` that fail, or draw a false title, for a value the cell allows. Those eleven notebooks were repaired. The notebooks of the other 97 lessons were not read in that way, so expect the same kind of fault there.

**Looked at in a browser.** All 87 moving pictures were opened in Chrome and every step's finished picture was looked at. What was seen, what was wrong and what that check does not cover are in `BROWSER_CHECK.md` (local/historical artifact omitted), `BROWSER_CHECK_2.md` (local/historical artifact omitted) and `BROWSER_CHECK_3.md` (local/historical artifact omitted).

**Run on a second machine.** The repository's tests, the lessons' programs among them, are also run on the DGX Spark (aarch64). The dated records are in `runs/gpu_tests/README.md` (local/historical artifact omitted).

**Not checked.**

- No person has worked through the course from the first lesson to the last. You are the first. The models that wrote and reviewed it cannot tell where a human beginner will actually stop.
- The assessments, worksheets, labs and projects of the original author copy were not reviewed in these passes; only the 108 lessons were.
- The moving pictures were looked at in one browser, on one machine. Motion was watched on a few pages; on the others only each step's finished picture.

**What that means for you.** Trust the numbers that a program prints: they are rerun by machine. Read the prose with care. When a step seems to be missing or a statement seems too general, it may be. Test it, write it in your log, and tell the mentor; a confirmed fault is worth fixing in the lesson.

## What does not apply in this repository

The original text of the lessons and several pages around them were written on another machine, for another folder layout. They are kept as they were written. These things in them do not hold here:

- **[START_HERE.md](START_HERE.md)** is the start page of the author copy. Use the [study guide](STUDY_GUIDE.md) instead; its last section lists, line by line, what START_HERE says that is different here.
- **how_to_open_book.md (not included in public edition)** describes how to reach a generated HTML textbook on the author's machine. That textbook is not part of this repository. Read the Markdown lessons: the step-by-step layer, the notebooks and the moving pictures exist only there.
- **Commands that begin with `uv run --offline python`** or with `cd` into the author's folder. Stay in the repository root and use `.venv/bin/python`, as on this page.
- **`tools/check_course.py`**, which the original texts tell you to run. Use `code/prereq_steps/common.py`. The paragraph "Which checks apply here" under [The step-by-step layer](#the-step-by-step-layer) says why.
- **Links from the original text into folders that were not imported.** The link checker counts them and does not fail on them; nothing in the step-by-step layer depends on them.
- **BUILD_STATUS.md (not included in public edition) and [COURSE_MAP.md](COURSE_MAP.md)** describe the author copy's plan, including material that was planned and never written. A plan is not a lesson.

Two parts of this folder are outside the course described on this page:

- **[linux/](linux/README.md)** is a separate course on Linux and Bash. It is partly written; its own BUILD_STATUS says which lessons exist. It does not carry the step-by-step layer and it was not reviewed in the passes above.
- **[harness/](harness/README.md)** holds the four harness lessons of Stage 14 and their projects. The lessons carry the step-by-step layer; the folder's own status pages are those of the author copy.

## Folder map

| Path | What it is |
|---|---|
| [STUDY_GUIDE.md](STUDY_GUIDE.md) | **the way in**: setup, the method, every lesson in order. Generated; do not edit by hand |
| `lessons/01_foundations/` … `lessons/09_information_and_learning/` | the 79 main lessons, 001 to 079, in nine folders |
| `references/` | page 000, notation, vocabulary, the study method, the environment of the author copy, sources |
| `research/machine_learning/`, `research/neural_networks/` | lessons ML01 to ML04 and NN01 to NN14, with the code each one builds |
| `documents/` | lessons DOC01 to DOC06: one folder per paper, with its tutorial and its program |
| `harness/` | lessons H001 to H004 and their projects |
| `figures/` | every figure the lessons show |
| `viz/` | the moving pictures: `index.html` (the gallery), `pages/`, `lib/`, `tools/`, `test/`; [viz/README.md](viz/README.md) |
| `assessments/` | seven stage assessments with worked solutions, and one spoken assessment |
| `exercises/`, `solutions/`, `labs/`, `projects/`, `tools/` | the Stage 1 worksheet and its answers, the calculator labs, ten projects, and the author copy's checkers |
| `linux/` | the separate Linux and Bash course (partly written) |
| `START_HERE.md`, `COURSE_MAP.md`, `BUILD_STATUS.md`, `README_original.md`, `how_to_open_book.md`, `MATH_HANDOFF.md`, `RESUME_TEXTBOOK.md`, `WORKSPACE_SCOPE.md` | pages of the author copy, kept as written |
| `../notebooks/prereq_steps/` | one notebook per lesson, and their index |
| `../notebooks/prereq_transformer/` | twelve Transformer notebooks copied from the author copy |
| `../code/prereq_steps/` | the checker (`common.py`), the scripts that draw the figures, the generators of the study guide and the indexes, and the tests |
| `../runs/prereq_steps_20261208/`, `../runs/prereq_viz_20261208/` | the records: what each job did, every review, every verdict, the browser checks |
| `../paper/` | the reference library: the papers that the lessons and the chapters cite, with a beginner's explainer for each; [paper/README.md](../paper/README.md) |
| `../work/prereq/` | **yours** |

## The step-by-step layer

Since 2026-12-08 the lessons of this track carry a **step-by-step layer**. The original text of each lesson is kept line for line. Around it, after every section, a part headed `### Step by step: …` takes the same idea slowly:

- **Say it aloud.** How to read each symbol and each line of code in words.
- **How to think about it.** The questions to ask, in order, before any calculation.
- **By hand, every step.** The calculation with no step left out, then a check by a different route.
- **In Python, line by line.** A short program, each line explained, with the output it really printed. A checker reruns every one of these programs and compares the output exactly: `.venv/bin/python code/prereq_steps/common.py` from the repository root.
- **Picture.** A figure drawn by a script in `code/prereq_steps/figures/`, with a sentence that says what to look at first.
- **Common mistake** and **Why a researcher cares**, the second with a pointer into the main program's code or chapters.

Each lesson then ends with four added sections: a small investigation with its prediction written first, more fully worked practice, a link to the lesson's notebook, and the sources that were opened.

The [notebook index](../notebooks/prereq_steps/README.md) lists every lesson that carries the layer, with its notebook. A lesson that is not in that list still has only its original text. If you have never programmed, read [Python for the step-by-step layer](references/000_python_for_the_step_by_step_layer.md) first: the early lessons use small pieces of Python before Stage 4 teaches them, and that page teaches each piece from nothing and ends with a lookup table of every construct.

**Which checks apply here.** The original texts tell you to run `tools/check_course.py` (for example references/ENVIRONMENT.md (not included in public edition) and lessons 072, 074 and 075). That checker belongs to the author copy. It compares each lesson's Python blocks with fixtures in `verification/`, a folder that was not imported, and it does not know the step-by-step layer. When it was run here on 2026-12-08 it stopped at a manifest failure for `documents/01_automatic_differentiation/results.json` before it reached any lesson. A failure from it says nothing about the lessons in this repository. Two checks do apply, both run from the repository root: `.venv/bin/python code/prereq_steps/common.py` reruns every program of the layer and compares its output, and `.venv/bin/python code/research/check_links.py` checks every link in every Markdown file under `prereq/`. Links from the original texts into `staging/` and `verification/` lead to folders that were not imported; the link check counts them and does not fail on them.

## Run here

Run shell commands from `/home/learner/Research/file.transformer`. Original commands beginning `cd /home/learner/file.oai` refer to the source machine; use this repository’s `prereq/` instead. Do not reuse the Spark venv on x86.

The declared project is **Python >=3.14,<3.15**, with NumPy locked by `uv.lock`. If Python 3.14 is available, the intended setup is:

```bash
UV_CACHE_DIR=/tmp/oai-uv-cache uv venv --python 3.14 prereq/.venv
UV_CACHE_DIR=/tmp/oai-uv-cache uv sync --project prereq --locked
OMP_NUM_THREADS=4 prereq/.venv/bin/python prereq/labs/foundations/01_arithmetic.py
```

This 3.14 setup is **unverified here**: offline interpreter discovery found no 3.14 installation. No interpreter or package was downloaded. The verified fallback is direct execution with the existing root venv, **CPython 3.13.5 / NumPy 2.5.3**, bypassing project resolution without changing its declared support range (checked again on 2026-12-09: the NumPy in `.venv` is 2.5.4, and `uv python list --offline` now does show a local CPython 3.14.8; the 3.14 route was still not run, because its first use creates an environment folder inside `prereq/`):

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/01_arithmetic.py
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/02_fractions.py
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/projects/02_resource_growth/analyze.py
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/research/neural_networks/from_scratch/gradient_audit.py
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/documents/01_automatic_differentiation/recreate.py
OMP_NUM_THREADS=4 .venv/bin/python -B prereq/projects/05_array_algebra/experiment.py
```

These are a sampled fallback, not certification of the entire course on 3.13 or 3.12. `uv sync --python .venv/bin/python --project prereq --locked` cannot provide this fallback: it correctly refuses 3.13. Several `--check` commands compare exact historical runtime/source metadata and will reject this x86/3.13 environment even when fresh mathematical checks pass. Preserve old evidence; put new observations under `runs/oai/` or your own learner directory. The whole-course checker also encounters missing excluded staging files.

The [copied Transformer notebooks](../notebooks/prereq_transformer/README.md) have their own kernel/environment requirements and a verified local fallback. Their default Run All checks supplied solutions; capstone learner slots still require your work. The [three dependency-free demos](../code/prereq/README.md) are short entries that run on the root venv.

## Main tutorial → companion

“Prerequisite” means a gap to repair; “deeper” means optional study beyond the main chapter. Ranges refer to the linked main lesson sequence or NN sequence, not a requirement to read every linked page immediately. Assessment thresholds and essential transfer checks are defined in the diagnostic addendum.

| Chapter | Prerequisite or deeper treatment | Why go there |
|---|---|---|
| 0: Foundations of AI/ML | [004](lessons/01_foundations/004_fractions.md)–[008](lessons/01_foundations/008_functions_coordinates_and_lines.md); [NN01](research/neural_networks/01_neurons_and_representations.md); [assessment 01](assessments/01_foundations.md) | Optional arithmetic and affine-model bridge; no entrance exam to begin the conceptual chapter. [Chapter 0](../tutorial/00_foundations_ai_ml_deep_learning.md) is the conceptual entry. |
| 1: The big picture | [study guide](STUDY_GUIDE.md) (in the author copy: [START_HERE](START_HERE.md)); [study method](references/STUDY_METHOD.md) | Predict, calculate, explain and keep evidence from the first session. |
| 2: Math from zero | [001](lessons/01_foundations/001_learning_and_running_python.md)–[030](lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md); [assessment 01](assessments/01_foundations.md)–[assessment 03](assessments/03_linear_algebra.md) | Repair arithmetic, log, sum, vector and matrix gaps at a slower pace. |
| 3: Neural networks | [NN01](research/neural_networks/01_neurons_and_representations.md)–[NN03](research/neural_networks/03_building_testing_and_training.md); [039](lessons/05_calculus/039_derivatives_as_local_linear_maps.md)–[046](lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) | Prove affine XOR limits and derive the small network before reading whole-model backprop. |
| 4: Coding from zero | [031](lessons/04_python/031_values_names_and_types.md)–[036](lessons/04_python/036_files_and_data_validation.md); [059](lessons/07_scientific_python/059_iterators_generators_and_batching.md)–[064](lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md); [assessment 04](assessments/04_python_core.md) and [assessment 07](assessments/07_scientific_python.md) | Trace aliases, contracts, batches, storage and array axes before trusting autograd. |
| 5: Sequences before Transformers | [015](lessons/02_algebra/015_sequences_sums_and_recurrences.md); [052](lessons/06_probability/052_conditional_probability_bayes_and_independence.md)–[054](lessons/06_probability/054_expectation_and_conditional_expectation.md); [NN13](research/neural_networks/13_convolutions_shared_weights_and_pooling.md) | Recurrences, conditional laws and shared spatial weights support the comparisons; a delivered full RNN/LSTM course is not claimed. |
| 6: Attention intuition | [021](lessons/03_linear_algebra/021_vectors_and_shapes.md)–[023](lessons/03_linear_algebra/023_matrices_and_linear_maps.md); [030](lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md); [073](lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) | Read Q/K/V products, axes and normalized scores with defined domains. |
| 7: Transformer architecture | [Transformer tutorial](documents/03_transformer/TUTORIAL.md); [notebooks 00–05](../notebooks/prereq_transformer/README.md) | Trace a post-LN encoder–decoder and parameter ownership with small arrays. |
| 8: Math deep dive | [045](lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md)–[046](lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md); [055](lessons/06_probability/055_variance_covariance_and_correlation.md); [NN06](research/neural_networks/06_array_reverse_mode.md); [assessment 05](assessments/05_calculus_core.md) | Derive adjoints and covariance assumptions underlying attention derivatives and score scaling. |
| 9: Build it yourself | [notebooks 00–11](../notebooks/prereq_transformer/README.md); [assessment 07](assessments/07_scientific_python.md) | Use independent NumPy reconstruction exercises alongside the PyTorch build. |
| 10: Training and inference | [Adam](documents/02_adam/TUTORIAL.md); [NN07](research/neural_networks/07_minibatches_and_held_out_evaluation.md); [notebooks 07–10](../notebooks/prereq_transformer/README.md) | Make token denominators, optimizer/sampler state and EOS search rules explicit. |
| 11: Using Transformers | [036](lessons/04_python/036_files_and_data_validation.md); [NN07](research/neural_networks/07_minibatches_and_held_out_evaluation.md) | Validate inputs and held-out evaluation; this companion does not replace current library/API instructions. |
| 12: After the paper | [NN10](research/neural_networks/10_regularization_dropout_and_stopping.md)–[NN12](research/neural_networks/12_residual_connections_and_path_sums.md) | Deepen normalization, residual paths and regularization; modern-model history stays here. |
| 13: Exercises/glossary | [assessments](assessments); [notation](references/NOTATION.md) | Use closed-book transfer problems and remediation instead of treating execution as mastery. |
| 14: Tokenization | [019](lessons/02_algebra/019_counting_and_combinatorics.md)–[020](lessons/02_algebra/020_graphs_and_growth_of_algorithms.md); [notebook 01](../notebooks/prereq_transformer/01_tokens_shapes_embeddings_positions.ipynb) | Counting and a scoped BPE/embedding example support vocabulary reasoning; retain our full tokenizer chapter. |
| 15: Backprop by hand | [039](lessons/05_calculus/039_derivatives_as_local_linear_maps.md)–[046](lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md); [061](lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md)–[064](lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md); [NN04](research/neural_networks/04_gradient_audits_and_numerical_failures.md)–[NN06](research/neural_networks/06_array_reverse_mode.md); [AD traces](documents/01_automatic_differentiation/TUTORIAL.md); [gradient audit](research/neural_networks/GRADIENT_AUDIT_REPORT.md); [notebook 06](../notebooks/prereq_transformer/06_whole_graph_backward_and_audits.ipynb) | Go deeper on generic tapes, shared edges, seeds, shape adjoints and audit failures; our chapter supplies the decoder-only NumPy/PyTorch comparison. |
| 16: Probability/information | [051](lessons/06_probability/051_sample_spaces_events_and_probability.md)–[058](lessons/06_probability/058_concentration_and_laws_of_large_numbers.md); [072](lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md)–[074](lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md); [assessment 06](assessments/06_probability_core.md) | Derive expectation, covariance, finite KL and selection bounds; compression and calibration applications remain in our chapter. |
| 17: Linear algebra deeper | [021](lessons/03_linear_algebra/021_vectors_and_shapes.md)–[030](lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md); [047](lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md); [065](lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md)–[071](lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md); [075](lessons/08_deeper_linear_algebra/075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md)–[079](lessons/08_deeper_linear_algebra/079_polynomial_root_residuals_conditioning_and_newton_methods.md); [assessment 03](assessments/03_linear_algebra.md) | Develop proofs and numerical error contracts beyond our rank/SVD/LoRA treatment; later spectral topics are optional depth. |
| 18: Optimization | [047](lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)–[048](lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md); [055](lessons/06_probability/055_variance_covariance_and_correlation.md); [063](lessons/07_scientific_python/063_floating_point_rounding_and_error.md); [Adam](documents/02_adam/TUTORIAL.md); [NN08](research/neural_networks/08_initialization_and_signal_propagation.md)–[NN12](research/neural_networks/12_residual_connections_and_path_sums.md) | Derive curvature, moment correction, epsilon placement and state; distinguish mechanism evidence from optimizer superiority. |
| 19: Modern GPT | [NN09](research/neural_networks/09_trainable_deep_dense_networks.md)–[NN12](research/neural_networks/12_residual_connections_and_path_sums.md); [dense supplement](research/neural_networks/dense_training_extensions/README.md) | Alternative dense-network route through full forward/backward/update/resume before the modern GPT lab. |
| 20: Inside a trained Transformer | [027](lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md)–[029](lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md); [NN07](research/neural_networks/07_minibatches_and_held_out_evaluation.md) | Projections and selection discipline support probes; no delivered mechanistic-interpretability replacement. |
| 21: Annotated paper | [Transformer tutorial](documents/03_transformer/TUTORIAL.md); [document source record](documents/03_transformer/SOURCE.md) | Compare equation mechanisms with the original paper; keep local toy results separate from translation claims. |
| 22: Scaling and systems | [005](lessons/01_foundations/005_ratios_percentages_and_units.md)–[006](lessons/01_foundations/006_powers_roots_and_scale.md); [020](lessons/02_algebra/020_graphs_and_growth_of_algorithms.md); [resource growth](projects/02_resource_growth/README.md) | Separate counts, units and asymptotic growth from measured hardware throughput. |
| 23: Reproducing the paper | [Transformer tutorial](documents/03_transformer/TUTORIAL.md); [NN07](research/neural_networks/07_minibatches_and_held_out_evaluation.md); [notebook protocol](documents/03_transformer/notebooks/DEMO_PROTOCOL.md) | Study scoped protocols and retained weak results before WMT; these are not BLEU reproductions. |
| 24: Post-training | [052](lessons/06_probability/052_conditional_probability_bayes_and_independence.md)–[054](lessons/06_probability/054_expectation_and_conditional_expectation.md); [072](lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md)–[074](lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md); [assessment 06](assessments/06_probability_core.md) | Conditioning, log loss and KL support objectives; SFT/PPO/DPO are planned in the companion, not delivered replacements. |
| 25: Efficient attention/SSMs | [020](lessons/02_algebra/020_graphs_and_growth_of_algorithms.md); [050](lessons/05_calculus/050_differential_equations_and_euler_error.md); [063](lessons/07_scientific_python/063_floating_point_rounding_and_error.md); [073](lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) | Counts, scalar ODE/Euler stability and stable log sums provide foundations; no full FlashAttention/Mamba implementation is claimed here. |
| 26: Beyond text | [NN13](research/neural_networks/13_convolutions_shared_weights_and_pooling.md); [030](lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md); [072](lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md)–[073](lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) | Window coordinates, shared-weight reverse and logits prepare vision tensors; CLIP/diffusion remain beyond the delivered companion. |

## Companion → main program

| Delivered module | Return to our program | Use |
|---|---|---|
| Foundations 001–008 | 0–2, 22 | Arithmetic, fractions, units, scale and functions |
| Algebra 009–020 | 2, 5–8, 14, 22, 25 | Proofs, logs, sums, rotations, counting and growth |
| Linear algebra 021–030 | 2, 6–9, 17, 20, 26 | Shapes, projections, systems, rank and SVD |
| Python 031–036 | 4, 9, 19, 23; later 39 | Contracts, ownership and validated files |
| Calculus 037–046 | 8, 15 | Local linear maps, Jacobians and shared-path reverse mode |
| Calculus extensions 047–050 | 17–18, 25 | Spectral theorem, curvature, descent and scalar ODEs |
| Probability 051–058 | 8, 10, 16, 18, 24; later 42 | Covariance assumptions, conditioning and evaluation bounds |
| Scientific Python 059–064 | 4, 9, 15, 18–19; later 40 | Iteration, arrays, adjoints and numerical contracts |
| Deeper algebra 065–071, 075–079 | 17; later 40 | QR/SVD/PCA and optional spectral/numerical proof depth |
| Information/learning 072–074 | 10, 16, 24; later 42 | Stable logits, finite KL and fixed-family selection |
| NN01–03 | 3, 15 | Dense networks, explicit backprop and training |
| NN04–06 | 8, 15 | Gradient audits, scalar and array AD |
| NN07 | 10, 19, 23; later 36, 42 | Minibatch weighting, splits, baselines and resume |
| NN08–12 + dense supplement | 15, 18–19 | Initialization, deep dense nets, dropout, normalization and residual paths |
| NN13 | 5, 26 | Convolution/pooling coordinate and reverse rules |
| Classical ML01–04 + two projects | 0, 17, 20; later 39, 42, 47 | Risk/splits, QR regression, train-only features and capacity |
| Document 01 AD | 15 | Forward pairs, reverse traces and negative controls |
| Document 02 Adam | 10, 18 | Corrected moments, epsilon conventions and continuation |
| Document 03 Transformer + notebooks | 7–10, 15, 21, 23 | Original-style mechanisms, reconstruction and evidence limits |
| Document 04 backprop | 3, 15, 18 | Historical symmetry task, sigmoid gradients and retained failures |
| Document 05 initialization | 18 | Signal propagation mechanisms, not benchmark training |
| Document 06 perceptron | 0, 3; later 47, 49 | Historical alpha mechanism and scoped recreation |
| Projects 01–02 | 2, 22 | Measurement validity and exact resource counting |
| Projects 03–05 | 8, 15–17 | Exact linear algebra, finite probability and array adjoints |
| Projects 06–10 | 16–18; later 40 | Numerical QR/SVD/PCA, stable logits and bounded eigen experiments; inspect missing dependencies first |
| Worksheets, solutions, assessments 01–07 + language | Diagnostic, 2–4, 8–9, 15–18; study guide 38 | Closed-book attempt, correction, then a changed fixture |
| References | Every chapter; MENTOR.md and study guide 38 | Say notation aloud; distinguish definitions, assumptions and evidence |
| Linux 001–016 + networking units/SSH readings | 27, 27b, 29–30, 36 | Linked systems companion; guest networking protocols are specifications, not observed labs |
| Harness001–004 and projects | 35, 45, 51 | Optional state-machine/tool-runtime study; 004 has conflicting older navigation status; use the bounded publication entry in BUILD_STATUS |
| Planned advanced math, C/AArch64/GDB, modern architectures and remaining 24 papers | No delivered gate | Follow the main tutorial’s implemented route; a roadmap is not a prerequisite lesson |

Use the [study method](references/STUDY_METHOD.md) with this repository’s [mentor loop](../MENTOR.md): prediction → hand derivation → implementation → result → spoken explanation → critique and next experiment. Preserve both the wrong prediction and corrected reasoning in your research log. The integration survey (local/historical artifact omitted) ranks candidates for future appendices and records what remains unverified.

## Provenance

**Provenance:** OpenAI Astra and Sol-6.1 authored this material in `~/file.oai` on the owner’s DGX Spark, 2026-10-03..06. The curated import preserves their lessons, solutions and historical reports. Original README (not included in public edition) preserves the previous navigation. Integration verification was performed on the owner’s x86 CPU workstation; historical Spark measurements are not new local measurements.

The pages of the author copy: [START_HERE](START_HERE.md), [COURSE_MAP](COURSE_MAP.md) and BUILD_STATUS (not included in public edition) retain the original sequence. The latest delivered snapshot is 79 main lessons, 13 NN chapters, four classical-ML chapters, six scoped document recreations, twelve Transformer notebooks, sixteen Linux lessons and four harness lesson files. BUILD_STATUS reports Harness001–004 delivered in bounded scopes, although START_HERE still calls 004 draft. A fourteenth NN sequence chapter exists on disk but is not promoted in the authoritative delivered inventory. File count is not completion. Later historical paragraphs can have older counts. Twenty-four planned paper recreations and much of the advanced curriculum remain unfinished. (That snapshot counts 13 neural-network chapters. This repository has fourteen: NN14, on sequence networks, is in the same folder, carries the step-by-step layer and is the last lesson of Stage 12 in the study guide.)

The generated HTML textbook (not included in public edition) is available in the owner’s curated working copy but git-ignored; a fresh git checkout may not contain it (this checkout does not, as of 2026-12-09, so that link leads nowhere here). Markdown is the portable reading route. Caches, staging, verification artifacts and bulk arrays were excluded from the import. Some original links/checkers consequently fail; see the survey (local/historical artifact omitted) before interpreting old “accepted” claims.
