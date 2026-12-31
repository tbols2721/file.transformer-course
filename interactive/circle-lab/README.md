# Circle Lab

Open [circle-lab.html](circle-lab.html) directly in a browser. The file includes
all six explorations, diagrams, explanations, exercises and Python examples.
It needs JavaScript but no connection, companion files, accounts or saved data.
It never writes learner files. Reset all clears this page's in-memory state.

The connected route is Build a Circle → Walk the Rim → Fill the Disk → Read a
Triangle → Rotate and Trace → Chords and Tangents (optional depth). Begin with
coordinates and distances; no trigonometry is assumed. Each lab has a written
formula reading, definitions, derivation, mental model with limits, worked
numbers, gated prediction, experiment, transfer answer and executed plain-Python
check. Expand the reading before continuing. A numeric diagram is available
beside the controls.

The circle's center, radius and signed angle carry across navigation. The free
test point, nonnegative sector angle, minor chord angle and time are explicitly
separate. Build can seed the shared angle from a test point's principal bearing.
It cannot recover winding from a point. Predictions and open explanations survive
navigation inside one open page; invalid text does not alter the last valid
geometry, and navigation discards that invalid draft. Nothing persists on close.

## Source and checks

Edit `source/`, then rebuild using Python's standard library:

```bash
OMP_NUM_THREADS=4 python3 interactive/circle-lab/build.py
node interactive/circle-lab/tests/test_math.js
OMP_NUM_THREADS=4 python3 -m unittest discover \
  -s interactive/circle-lab/tests -p test_package.py -v
```

The build is deterministic. The package tests reproduce every displayed Python
output, check all six teaching contracts, verify standalone assembly and scan
for remote resources, persistence and arbitrary evaluation. Pure mathematical
fixtures use absolute/relative tolerance of 10⁻⁹. Inputs are finite and bounded;
nonzero magnitudes below 10⁻⁸ are rejected visibly. Internals retain entered
values. Main results round to six decimal places; a numeric table exposes 17
significant digits. Tiny cardinal residuals may display as approximately zero.

The browser harness uses an existing Playwright module and Chrome, with fresh
profiles, offline contexts and request interception:

```bash
OMP_NUM_THREADS=4 PLAYWRIGHT_MODULE=/path/to/playwright \
  CHROME_PATH=/usr/bin/google-chrome QA_OUTPUT=/tmp/circle-lab-qa \
  node interactive/circle-lab/tests/qa.cjs
```

It checks desktop/mobile, keyboard, actual touch dragging, reset/navigation,
sustained vertical gestures without scroll/cancellation, ordinary background
scrolling, invalid input recovery, fine fractions, exact worked fixtures, near-domain
boundaries, elapsed-time playback, pause, scrubbing, reduced motion, numeric
alternatives, geometry bounds and direct `file://` opening. Physical pointer
fixtures allow 0.0001 degrees for finite pixel-coordinate precision; mathematical
fixtures retain their stricter tolerance. No dependencies are installed by the
harness. Screenshots are written to its chosen output directory.

[DESIGN.md](DESIGN.md) records the concept system. [RECOVERY.md](RECOVERY.md)
records verification, provenance, fidelity refinements and limitations.
The standalone HTML contains no dependency on Change Lab or a repository link.
For the existing architecture, see [Change Lab](../change-lab/README.md).
