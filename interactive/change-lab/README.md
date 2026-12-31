# Change Lab

Open `change-lab.html` directly in a browser. This file contains its styles,
scripts, explanations, worked examples, prediction exercises and numeric plot
alternatives. It works without an internet connection or companion Markdown.
Nothing is saved between browser sessions or written to learner files.

The three explorations are signed change and slope for the square (with an
absolute-value corner), held-fixed coordinates for `x² + 3y`, and a deliberate
step for `(x² + y²)/2`. Expand each explanation before moving on. A prediction
attempt is required to reveal its worked answer; attempts survive navigation
within the open page. Reset clears the current exploration's state.

## Source and verification

`source/` is the editable implementation. Rebuild the standalone file with:

```bash
OMP_NUM_THREADS=4 python3 interactive/change-lab/build.py
node interactive/change-lab/tests/test_math.js
```

The optional browser harness uses an existing Playwright installation and
Chrome. It creates an isolated offline browser context, never accesses a user
profile, and writes screenshots outside the repository. Run from the repo root:

```bash
OMP_NUM_THREADS=4 PLAYWRIGHT_MODULE=/path/to/playwright \
  CHROME_PATH=/usr/bin/google-chrome QA_OUTPUT=/tmp/change-lab-qa \
  node interactive/change-lab/tests/qa.cjs
```

`RECOVERY.md` records provenance, QA, fidelity decisions and remaining limits.
For optional deeper reading, use the merged twelve-unit textbook
[tutorial/00_math_foundations_3a_change_to_gradient.md](../../tutorial/00_math_foundations_3a_change_to_gradient.md).
The standalone HTML does not depend on that link. The parent task owns final
independent review.

Final handoff and current validation (not included in public edition) records the final main reconciliation, guard fixes, screenshots and confirmed Library version.
