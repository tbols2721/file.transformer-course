# Circle Lab provenance and verification

## Deliverable

`circle-lab.html` is the native, self-contained offline artifact. `source/` holds
separate authored content, pure mathematics, rendering/state code, styles and
shell. `build.py` assembles them with the Python standard library. No application
runtime dependency is downloaded or bundled. SHA-256:

```
3fbc2a785952ff77e96ba5dcd70b33353ab5529af82d07ba880c00e95d1ba8fe
```

The task checkout began at `e34e255ca245066ebe04e4e9391aa23b179af3c2`, on
`codex/circle-lab`. It was fast-forwarded before committing to the parent-specified integration baseline
`0bf0030db5d4c99c25b6a4482ea5c0f2eb0ed662`. The original Research checkout was not edited. No learner notes or credential
files were copied into this change. The implementation initially changed only
`interactive/circle-lab/`. The parent later authorized the narrow root README
and course-hub discoverability edits recorded below; other lessons and
completion code remain unchanged.

## Teaching and mathematics

The core route builds a circle, walks its rim, fills its disk, reads signed
projections and traces their history. Chords and tangents are optional depth.
Shared center/radius/angle state and an explicit test-bearing transfer connect
the modules. Distinct angles and domains are named in controls and prose.

Each reading defines its objects and units, derives the formulas in small steps,
works arithmetic, states a mental model and its limit, and includes a prediction,
explained answer, experiment, log prompt and transfer question. Six fixed
standard-library Python snippets reproduce the worked numbers; the browser
never runs user code. Their executed outputs are saved in
`evidence/python-snippets.txt` and checked byte-for-byte by package tests.

The pure model uses `hypot` for test-point distance, explicit numerical tolerance
for approximate boundary membership, signed/unwrapped angles for journeys,
separate modulo positions, radians in arc/sector formulas, and distinct zero/full
sector boundary rules. Zero radius and stationary height have explicit labels.
Projection ratios, inverse ambiguity and cardinal residuals are explained.
External tangent geometry distinguishes interior, boundary and exterior points,
and uses the factored difference of squares near the boundary. Finite polygons,
wedges and sampled curves are never described as proofs of limits.

## Functional QA

The flow under test was: open the standalone notebook → change geometry or time
→ compare labeled diagram and numeric alternative → predict/reveal → navigate
with shared state → reset all.

In-app browser acquisition was attempted and returned “Browser is not available:
iab”. The Browser skill was not exposed. The installed Playwright/Chrome fallback
used fresh isolated profiles, offline contexts and request interception. It also
opened the actual artifact via `file://`, with only the initial local document
read. No external or subresource requests occurred. No browser dependency was
installed. Screenshots were first written under `/tmp/circle-lab-qa` and then
copied into the requested evidence directory.

| Check | Result | Evidence |
|---|---|---|
| Pure mathematical fixtures | 33 groups passed; 10⁻⁹ absolute/relative tolerance | `evidence/math-fixtures.txt` |
| Python outputs / build / offline contract / local links | 6 package tests passed | `evidence/package-tests.txt` |
| Identity, meaningful content, no framework overlay | Pass | Desktop screenshots; standalone vanilla JS |
| Runtime and console health | No errors or warnings | `evidence/browser-qa.json` |
| Offline request checks | Zero attempted requests in set-content contexts | `evidence/browser-qa.json` |
| Browser interaction groups | 33 passed | `evidence/browser-qa.json` |
| Desktop and responsive widths | 1536×1024, 390×844, 320×740, 768×1024 | Desktop/mobile screenshots and JSON |
| Keyboard / actual touch / reset / navigation | Pass | JSON checks |
| Invalid values / fine fractions / domain boundaries | Pass | JSON checks |
| Elapsed-time playback / pause / time bound / reduced motion | Pass | JSON checks |
| Extreme radius/center and external geometry fit | Pass | JSON checks |

Sliders use a code-native ARIA implementation. Native range input serialization
changed some precise fractions independently of number fields. The replacement
stores the same internal value in both controls and supports arrows, Home/End,
PageUp/PageDown, mouse and touch. Invalid typed or keyboard values keep the last
valid diagram. Pointer fixtures allow 0.0001 degrees because browser pointer
coordinates have finite pixel precision; mathematical fixtures retain 10⁻⁹.

## Concept-to-render fidelity ledger

Built-in Image Gen created six complete desktop references at 1536×1024 plus a
mobile reference before UI coding. The final desktop renders use the same native
1536×1024 viewport. The mobile generated bitmap is 853×1823 rather than its
requested CSS dimensions; the real mobile viewport was checked at 390×844,
with additional 320 and 768 widths. Each concept and its final implementation
was inspected with `view_image`; functional checks were separate.

| Point inspected | Concept evidence | Render evidence / decision |
|---|---|---|
| White/ink/teal/coral palette | All `concept-*.png` | Retained exact tokens; no cream background, gradient or overlay |
| Serif hierarchy and sans controls | Measure/Project concepts | Georgia titles/formulas/rail and system controls retained; no browser-default control typography |
| Open columns and thin rail | All desktop concepts | 48px gutters, open diagram column and thin vertical rule; no nested cards or stock assets |
| Correct, readable diagrams | Measure/Project/Trace/Touch | Computed SVG replaces image-generated false coordinates; label scale and placement repaired; fit tests added |
| Finite wedges and rim ruler | Fill/Walk | Real circular arcs retain scallops; signed ruler shows direction and full journey; no finite proof claim |
| Heading / subtitle / nav copy | Six desktop concepts | Headings and navigation retained; corrected mathematical copy uses the acceptance plan and defined (h,k) |
| Responsive continuation | Mobile concept | Single column and two-row navigation retained; invented mobile icons/cards removed in favor of the desktop text family |
| Live results and control reach | Measure/Trace/Touch | Result strip moved near the diagram; rim/sector controls move above the plots and desktop motion/contact controls use one row for first-viewport reach; added free-point controls and experiment row |
| Motion | Trace | Explicit Play/Pause; no autoplay; reduced motion advances one deliberate step |

Above-the-fold copy comparison: the six main headings and subtitles, Circle Lab,
Measure/Walk/Fill/Project/Trace/Touch, Reset all, and the reading/Python labels
match the coordinated desktop direction. Intentional additions are Mental model,
Where it stops, We say, Try an experiment, precision/domain guidance and exact
live measurements. “Predict then check” uses a comma consistently. The initial
concept's (a,b) notation, forced rim point and generated numerical claims were
superseded by the mathematical acceptance plan; these are instructional
corrections, not claims that the generated figures were accurate. Layout and copy
adaptations are documented here. The implementation was faithfully checked
against the accepted notebook design system with those explicit refinements.
No known clipping, unreadable primary content, broken controls or unresolved
material implementation defect remains.

## Repository gates and environment restoration

The gate logs retain each attempt, including failures. A fresh clone lacked its
ignored virtualenv, public course assets and author checkpoints, and the default
sandbox blocked localhost fixture servers. Existing dependencies were reused.
Course/author assets were borrowed locally; course files guarded by containment
tests were copied inside this checkout. They are ignored and are not in the PR.
No learner `work/` assets were borrowed. Full-suite tests generated only disposable
work under this task checkout; the original learner checkout stayed untouched.

- Hub on the final baseline: 18 passed (`evidence/gate-hub-integrated.txt`).
- Researcher thread on the final baseline: 108 lessons, mean 100.0
  (`evidence/gate-thread-integrated.txt`).
- Repository links on the final baseline: 5,316 paths, zero missing targets
  (`evidence/gate-links-integrated.txt`). The earlier baseline also passed after
  local asset restoration (`evidence/gate-links-with-local-assets.txt`).
- Initial CPU attempts and restoration details remain in `evidence/gate-full*.txt`
  and the restoration JSON files. The pre-integration final run passed 3,278 tests, with 12 skips and 4 expected
  failures. The complete gate on the approved final baseline also passed: 3,278
  passed, 12 skipped, 4 expected failures in 190.05 seconds, exit 0
  (`evidence/gate-full-integrated.txt`).

## Practical limits

The browser automation covered Chromium on Linux, not Safari/Firefox or a manual
screen-reader session. All geometry has a synchronized numeric alternative and
keyboard-accessible controls, but that is not a claim of a full accessibility
audit. Playback displays a finite eight-second window and stops at its end.
The input bounds and nonzero precision floor are explicit; mathematical formulas
can apply outside those pedagogical bounds. Pixel diagrams and floating-point
arithmetic remain representations of exact mathematics. No hosting or deployment
was performed. Final independent review and native-file delivery belong to the
parent task.

## Independent review corrections

The pre-correction native file reproduced an out-of-bounds circumscribed triangle
(r = 10, n = 3, center at origin: outer y coordinates −77.79 and 567.79 in
a 0–520 viewBox), zero Fill touch targets with no change from α = 90 degrees,
and natural decimal typing that rewrote an intended 1.25 to 251.

Walk now fits the circumradius r/cos(π/n), including diagram labels. Fill has a
visible sector-end handle with the same minimum 44-pixel touch target as the
other labs; its numeric and keyboard controls remain available. Valid input
events update the model and paired slider without rewriting the active edit
buffer. Keyboard steps and presets still explicitly replace the input value.
The secant uses its analytic unit direction at θ + β/2 rather than dividing
rounded endpoint differences: minimum-valid r = 10⁻⁸ cm and β = 10⁻⁸ degrees
can yield identical plotted endpoints while the exact-model chord is positive.
Walk defines trigonometric tangent and derives its finite polygon formulas,
with a clear return path from Project. Navigation selectors now target buttons
explicitly, rather than including the main element's lesson-state attribute.

After these corrections all 33 math groups, five package tests (including all
six Python outputs), and 29 browser groups passed. New actual-touch, natural
typing, full polygon/label bounds and finite-SVG tests are in the maintained
harness. Updated desktop/mobile captures and artifact hashes describe the
corrected HTML. The required full repository gates were repeated after these corrections:
3,278 CPU tests passed, with 12 skips and four expected failures in 184.00
seconds (`evidence/gate-full-reviewed.txt`); hub 18 passed; links 5,316 paths
with zero missing; researcher 108 lessons, mean 100.0. Their reviewed gate
logs accompany the earlier attempts. Coordinate-label density adapts to the
actual rendered scale, and the extreme mobile triangle checks also reject
overlapping horizontal tick labels.

## Final copy, gesture and integration candidate

Fill now says “Double the radius. Quadruple the area.” The deterministic package
checks passed, including every Python output. Change Lab was inspected without
editing its files: its input handler updates only the paired input, preserving
the originating edit buffer. Nine character-by-character decimal/negative
checks across all three Change Lab explorations passed on the current-main
version at 0bf0030. Exact records are in `evidence/change-lab-typing-check.json`.
The Change Lab source and delivered HTML were not modified by this work.

The earlier Fill α = 0 sustained touch test received pointercancel after three
moves, scrolled from 63 to 100 pixels, and stopped near 15 degrees instead of
60. Changing touch-action after pointerdown cannot determine the active gesture;
see [Pointer Events §8.2](https://www.w3.org/TR/pointerevents3/#determining-supported-direct-manipulation-behavior).
The final implementation uses persistent, transparent, 44×44 CSS-pixel HTML
handles over the marked diagram points. Each declares touch-action: none before
touch starts. SVG diagrams can redraw without replacing these targets. Diagram
backgrounds keep pan-y; only actual draggable points reserve the gesture. Trace
has a time-marker handle on the wave, while its rotating circular point is not
a drag target. Numeric/keyboard alternatives remain available.

The native Chromium regression dispatches 12 moves with 20 ms pauses and real
wall-clock timestamps. All seven handle gestures completed with zero cancels,
no page scroll, an ending pointerup, and the expected final geometry/time. A
separate background gesture demonstrated ordinary page scrolling. Event/scroll
records are saved in `evidence/sustained-touch.json`. The old single diagonal
test is retained with physically paced input. A minimal plain-HTML control
showed that instantaneous injected moves could suppress the next tap even with
no Circle Lab code; paced input delivered the reset click. The maintained suite
still asserts the first reset tap changes the state; no assertion was relaxed.

Parent-approved main `3b0d77f07362926cfbcc5413ae62141190f25cbd` was merged without
rewriting history. No Circle files came from that merge. Integrated final gate
logs use the suffix `final-integrated`. The final browser suite has 33 passing
groups, no runtime/console errors and no attempted external requests.

The complete final-integrated CPU gate passed 3,303 tests, with 12 skips and four
expected failures in 185.06 seconds, exit 0. Hub: 18 passed. Link audit: 5,316
paths, zero missing. Researcher thread: 108 lessons, mean 100.0. The final native
HTML and all source/test hashes match `evidence/artifact-hashes.json`.

## Hero-equation notation correction

All six hero formulas were audited after the selective review. Walk, Fill and
Project each contain two independent equations. Semicolons separate the Walk
and Fill pairs; a line break separates the coordinate pair so neither equation
leaves a lone symbol on a narrow mobile line.
Measure, Trace and Touch each contain one equation and remain unchanged. Only
those three equation separators changed in authored content. Genuine
multiplication operators within equations and the optional-depth name separator
were not changed. Model, state, gesture, renderer and style sources remain
byte-for-byte identical to the reviewed head.

A targeted package regression requires each semicolon/line-separated hero clause
to have exactly one equality with a nonempty left and right side. It audits all
six heroes and all nine independent equations, without rejecting multiplication
dots inside one equation. The previous content fails this invariant at all three
reported pairs; `evidence/formula-negative-control.json` records that control.
All six package tests passed, including deterministic assembly, exact Python
outputs and all 33 mathematical fixture groups. Offline Chromium checked every
hero at 1536, 390 and 320 pixel widths: 18 layouts with no horizontal overflow,
no browser errors and no requests. Records are in `evidence/formula-layout.json`,
with desktop/mobile formula captures alongside them. The earlier full CPU and
33-group interaction gate apply to unchanged model/interaction code; this final
delta was checked with the affected package, math and formula-layout checks.

## Final integration and optional-lab discoverability

Parent-approved main `262cc3a63cc4963f8e117ddf64476a2762cef856`, including the
delivered Recursion Lab, was merged without rewriting history. A separate
documentation commit extends the existing README lab subsection to Change,
Circle and Recursion, with local-open and GitHub raw-download instructions.
The former `explore-with-change-lab` anchor is retained explicitly. All 19
existing README anchors remain; the new heading adds one anchor. A concise
paragraph replaces the single-lab companion paragraph inside the hub's existing
Day 0 section. Both explain temporary page state and no completion credit.
No lesson boundaries, catalogue entries or completion semantics were changed.

`evidence/discoverability-preservation.json` records the unchanged eight hub unit
titles and 112 catalogued lesson IDs. All 105 tracked Change Lab files and 28
Recursion Lab files are byte-identical to the approved main. Circle's reviewed
source, model, renderer, state, gesture, tests and standalone HTML remain
byte-identical to the notation head `35de51886cba33634d8f0e03d3e9b51d143a03c4`.
The final native HTML hash at the top of this record is unchanged.

Final integrated gates: 3,303 CPU tests passed, 12 skipped and four expected
failures in 184.28 seconds (exit 0); focused hub/reader/start tests: 203 passed
in 22.78 seconds; README/hub links and anchors: 457 checked, zero broken;
repository links: 5,323 paths, zero missing; researcher thread: 108 lessons,
mean 100.0. Circle's six package checks passed. The unchanged Change Lab passed
35 math fixtures and five package tests. Recursion passed 68 actual Python/model
comparisons and its deterministic embedding/offline check. Its first default
sandbox attempt blocked a local Python subprocess; the approved rerun passed
without changing tests or implementation. Logs use the suffixes
`discoverability` and `discoverability-integrated` in `evidence/`.

Only the parent-authorized README/hub prose and this evidence were added after
the notation candidate. The notation correction remains in its own earlier
commits. The PR remains draft; no additional external review, merge into main,
comment resolution or native-file delivery was performed.
