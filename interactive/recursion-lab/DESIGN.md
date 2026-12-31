# Recursion Lab design system

Built-in Image Gen concepts were generated before implementation. The primary
concept is `design/concept-definitions.png`; branching and mobile references
are `design/concept-branching.png` and `design/concept-mobile.png`.

The system extends Change Lab: true white background, ink #172d32, teal #06786f,
coral #bf523c, grid #dce7e7, muted #536770, wash #f1f7f6. Georgia headings,
equations and mental models; system sans-serif body and controls; monospace
Python. Desktop max width 1536px with 50px gutters, a 2:1 diagram/teaching split,
and a three-column reading/prediction/Python continuation. At phone width the
content flows vertically with 22px gutters. Controls and disclosures have
44px minimum targets. Thin rules and one ruled diagram preserve open notebook
structure; no decorative bitmap is shipped in the standalone file.

The allowed first-screen copy is the concept's brand, subtitle, five numbered
lab names, lesson heading/subtitle, Back, Step, Reset, Repeat, Descent and return,
Read the definition, Predict before stepping, Python check, and formula reading.
Required functional additions are Play/Pause, bounded input guidance, call IDs,
textual phase/status labels, exact counters, after-event snapshot explanation,
model disclosure, text alternatives and root-inclusive depth conventions.

The detailed acceptance plan supersedes generated algorithm labels: triangular
numbers are called triangle/T, numeric inputs are 0–8, factorial supplies the
frame lesson, and seeded memo caches match Python. Concept pictures are layout
references, never sources of mathematical geometry or counters. The generated
branching diagram contains extra calls and inconsistent counters; the real
model follows verified left-first Python calls. The diagram uses a nested call
outline with explicit caller IDs instead of crossed graphical edges, preserving
legibility at 67 naive calls and on phones. Completed calls remain as history;
the current active stack is separately labeled, so return never leaves a frame
on the stack. Extra semantic counters move the reading continuation lower than
the compact concept. Native number/range inputs and text-only controls preserve
keyboard affordances; no raster screenshot serves as UI.

Presentation timing preserves predictions: the diagram contains only calls
entered by the selected snapshot. Before entry it gives an empty-state text
alternative. Returns, history rows and counters use only elapsed events; the
final total appears only after completion, and the event label gives no future
length. Back removes later calls, returns, history and the final total. Warm
cache preparation remains honest visible starting data. Full precomputed traces
remain internal so algorithms, replay and exact model verification are unchanged.
