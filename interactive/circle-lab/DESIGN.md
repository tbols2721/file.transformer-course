# Circle Lab design system

Built-in Image Gen produced six full desktop concepts before UI implementation,
plus a mobile continuation. They are in `evidence/concept-*.png`. The concepts are
composition references, never teaching diagrams or bundled product imagery.
Correct SVG geometry, text and controls remain code-native.

White #fff; ink #172d32; teal #06786f; coral #bf523c; grid #dce7e7;
muted text #536770. Georgia headings, equations and teaching rail; system sans
controls, body detail and plot labels. Open 1.75:1 diagram/teaching columns,
48px desktop gutters, 36px rail inset, thin rules, 5px input corners, no shadows.
Mobile has 22px gutters, a two-row text navigation and a single reading column.
Tap targets are at least 44px; plots have explicit numeric alternatives.

The full learning plan supersedes image-generated mathematical copy. Symbols
use center (h,k), not the first concept's (a,b). Build has a free test point, not
a point forced onto the boundary. The initial fixture is the shifted 3–4–5
triangle. All six explorations reuse the circle, with separate sector and chord
angles. An additional experiment disclosure makes the prediction/experiment/log
loop explicit. Mobile uses the desktop's text navigation rather than invented
icons in the generated mobile concept. Generated false geometry and arithmetic
were replaced by computed exact geometry and executed fixtures.

Sliders are code-native ARIA sliders with keyboard and pointer interaction.
Native range serialization rounded some fractional values independently of
number fields. Both controls now carry the same value without quantization.
No motion runs automatically; reduced motion replaces Play with an explicit step.

See RECOVERY.md for final fidelity evidence, copy decisions and test scope.
