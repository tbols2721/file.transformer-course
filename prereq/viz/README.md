# Moving pictures for the prerequisite course

Each page in `pages/` shows one idea of one lesson in motion: a picture that is built up one step at a time, in
the way a good teacher builds a drawing on a board. The still figures of the lessons stay; these pages add what a
still figure cannot show, a quantity changing while you watch.

## How to open them

Open [`index.html`](index.html) in a browser: double-click the file in a file manager, or from the repository root

```bash
xdg-open prereq/viz/index.html        # Linux; on macOS use: open prereq/viz/index.html
```

No server and no installation are needed. Every lesson that has a moving picture links to it in a paragraph that
begins **Moving picture.**

## How to use one

1. Read the lesson part first and do its hand calculation. The page is not a replacement for it.
2. Press **Next** (or the → key) through the steps. Each step says what to look at and gives a line to say aloud.
3. Answer the **Predict first** questions before you move a slider. Type your answer, press Commit, then look.
4. Now try your own values with the sliders.
5. Open **Check it in Python** and run the program yourself. It prints the numbers the page shows. To run it, copy
   the program (not the output shown under it) into your practice file and run that file with the repository's
   Python, as the page 000 and lesson 001 of the course show: from the repository root,
   `OMP_NUM_THREADS=4 .venv/bin/python work/scratch/try.py`.

To see each step's finished picture without the motion, add `?still=1` to the page's address. A system setting that asks for reduced motion has the same effect.

In a window that is wider than tall the steps sit beside the picture. In a window that is taller than wide (or narrower than 900 pixels) the picture takes the full width and the steps sit under it.

## What each page contains

| Part | What it is for |
|---|---|
| Step by step | the guided walk: 4 to 8 steps, each with "what to look at" and "say it aloud" |
| Try it | sliders, choices and switches for your own experiments |
| Read-outs (under the picture) | the exact numbers behind the picture, updated as it moves |
| Predict first, then look | at least two questions you answer before the picture shows you |
| Check it in Python | a short program and the output it really printed |

## How they are built, and how they are checked

- `lib/viz2d.js` is the drawing surface and the page controller; `lib/viz3d.js` is the 3D stage; `lib/mathx.js` holds
  the calculations (sums, slopes, matrices, complex numbers, chance), with no drawing in it; `lib/viz.css` is the one
  theme. They are classic scripts with no build step, so a page opens straight from the file system.
- **Two-dimensional pictures use only the browser's canvas.** Nothing is downloaded.
- **Three-dimensional pictures use three.js** (MIT licence), version 0.149.0. `lib/viz3d.js` looks first for
  `vendor/three.min.js`. If that file is absent it loads the same version from a public web server
  (`https://cdn.jsdelivr.net/npm/three@0.149.0/build/three.min.js`), which needs an internet connection. A browser
  may keep a copy after the first time, but do not count on it. To use the 3D pages offline, save that file as
  `prereq/viz/vendor/three.min.js`. (As of 2026-12-09 that file has not been saved in this repository.)
- `node --test prereq/viz/test/` runs two sets of tests: the calculations in `lib/mathx.js` against values worked
  by hand, and every page script without a browser (each step is entered, each control is moved to both ends, the
  picture is drawn on a recording surface, and every read-out and answer must be a finite number).
- `code/prereq_steps/test_viz.py` (part of the repository's pytest suite) runs those Node tests, checks every
  page's structure and links, and **runs the Python program of every page and compares its output exactly**.
- `code/prereq_steps/make_viz_index.py` builds `pages/manifest.js`, the list the gallery reads, from each page's
  own `<meta name="viz:...">` tags; `--check` fails when it is out of date.
- The automated tests cannot see a picture. Every page was therefore also opened in Chrome and looked at step by
  step, and several faults in the kit were found and repaired that way. What was looked at, what was wrong and
  what the check does not cover are recorded in
  `runs/prereq_viz_20261208/BROWSER_CHECK.md` (local/historical artifact omitted)
  (the first 38 pages),
  `BROWSER_CHECK_2.md` (local/historical artifact omitted) (the next sixteen) and
  `BROWSER_CHECK_3.md` (local/historical artifact omitted) (the last 33).
- `tools/` holds the three aids used for that check: `contact_sheet.js` (every step of one page on one sheet),
  `walk_all.js` (steps through every page of the gallery at two window shapes and reports script errors and
  stretched pictures; it compares sizes only after the browser has painted, and lists a page as "unpainted" when
  the window was hidden or covered) and `view_report.cjs` (how much of its frame each 2D picture uses). Each file
  begins with how to run it.

## Writing a new page

Copy `pages/043_riemann_sums.html` and `.js` (2D) or `pages/045_surface_gradient.html` and `.js` (3D). The rules a
page follows are in `runs/prereq_viz_20261208/BRIEF.md` (local/historical artifact omitted).

These pictures are original work made for this course. Their step-by-step visual manner follows a tradition of
mathematical animation that readers may know from 3Blue1Brown and Welch Labs; no asset of either is used.
