# Recursion Lab

Open **[recursion-lab.html](recursion-lab.html)** directly in a browser. It is a
complete offline notebook: all explanations, controls, diagrams, Python text,
predictions and text alternatives are inside that one file. It makes no network
requests and saves nothing between sessions.

Follow the five connected labs in order:

1. Define triangular numbers, reach a base case, and distinguish induction from execution.
2. Trace factorial frames and returned values; explain the empty product.
3. Compare the same sum with a loop and prove its running invariant.
4. Count naive Fibonacci calls and compare explicitly seeded cold and warm memo caches.
5. Total weighted fictional trees, with controlled changes to weights and structure.

Step and Back select after-event snapshots. Play advances automatically until
paused or complete. Repeat restarts the current valid input. Reset restores the
current lab's defaults and clears its prediction. Edits stop playback and rebuild
the trace. Predictions remain only in memory while this page is open.

The animation is a transparent JavaScript model of the displayed Python, not a
Python interpreter. Copy the complete snippets to local Python files to execute
them. No arbitrary code is evaluated in the browser. Numeric inputs are integers
0–8. Tree weights are 0–20, with at most 12 distinct nodes and 4 active levels.
The presets never inspect folders or allow cycles. Python recursion limits are
unchanged. All displayed integer results are exact within these bounds.

## Editable source and checks

`source/` contains the model, content, layout and controller. `python/` contains
the exact displayed runnable snippets. `build.py` embeds these into deterministic
self-contained HTML using only the Python standard library. From the repository
root:

```bash
OMP_NUM_THREADS=4 python3 interactive/recursion-lab/build.py
OMP_NUM_THREADS=4 node interactive/recursion-lab/tests/test_model.cjs
```

The model test executes actual Python and profiles calls and returns for every
bounded numeric input, mode, and tree preset. Python 3.10+ and Node 18+ suffice.
The browser harness uses an existing Playwright package and Chrome, with fresh
isolated offline contexts and screenshots outside the repository:

```bash
OMP_NUM_THREADS=4 PLAYWRIGHT_MODULE=/path/to/playwright \
  CHROME_PATH=/usr/bin/google-chrome QA_OUTPUT=/tmp/recursion-lab-qa \
  node interactive/recursion-lab/tests/qa.cjs
```

No dependency installation is needed by the HTML. [DESIGN.md](DESIGN.md) records
the concept system and intentional correctness refinements. VERIFICATION.md (not included in public edition)
records executed checks and limits. This directory is the coordination path for
later front-door links; it does not modify the root README or Circle Labs.
