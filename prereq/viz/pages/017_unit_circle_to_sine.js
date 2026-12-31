/* Lesson 017: carry the height of a unit-circle point onto a graph against radians. */
(function () {
  'use strict';
  const C = Viz.colors, PI = Math.PI, TAU = 2 * PI, X = 2.7;
  const marks = [[0, '0'], [PI / 2, 'π/2'], [PI, 'π'], [3 * PI / 2, '3π/2'], [TAU, '2π rad']];
  const reset = (api, theta, layer) => api.set({ theta, layer, playing: false });

  Viz.page({
    view: { xmin: -1.6, xmax: 9.6, ymin: -1.8, ymax: 1.8, equal: true },
    state: { theta: 0, layer: 0, playing: false },
    draw(p, s) {
      const [c, h] = MathX.cx.cis(s.theta), one = MathX.cx.cis(1);
      p.clear();
      p.line(-1.2, 0, 1.2, 0, { color: C.dim, width: 1 });
      p.line(0, -1.2, 0, 1.2, { color: C.dim, width: 1 });
      p.circle(0, 0, 1, { color: C.blue, width: 2 });
      marks.slice(0, 4).forEach(([a]) => { const v = MathX.cx.cis(a); p.dot(...v, { color: C.dim, r: 3 }); });
      p.line(0, 0, c, h, { color: C.blue, width: 2 });
      p.text('r = 1', 0, -1.35, { color: C.blue, align: 'center', dy: 6 });
      if (s.layer >= 1) {
        p.path(MathX.linspace(0, s.theta, 160).map(a => MathX.cx.cis(a)), { color: C.yellow, width: 4 });
        p.dot(...one, { color: C.yellow, ring: true, r: 9 });
        p.text('θ = 1', ...one, { color: C.yellow, dx: 12, dy: -20, size: 12 });
      }
      if (s.layer >= 2) {
        p.line(0, 0, c, 0, { color: C.teal, width: 4 });
        p.line(c, 0, c, h, { color: C.orange, width: 3 });
        if (s.layer < 3) {
          p.text('cos θ', c / 2, 0, { color: C.teal, align: 'center', dy: 22 });
          p.text('sin θ', c, h / 2, { color: C.orange, align: c < 0 ? 'right' : 'left', dx: c < 0 ? -12 : 12 });
        }
      }
      if (s.layer >= 3) {
        p.line(X, 0, X + TAU + 0.15, 0, { color: C.dim, width: 1 });
        p.line(X, -1.2, X, 1.2, { color: C.dim, width: 1 });
        p.text('y = sin θ', X, 1.4, { color: C.blue, dx: 8, dy: -5 });
        marks.forEach(([a, label]) => {
          p.line(X + a, -0.05, X + a, 0.05, { color: C.dim, width: 1 });
          p.text(label, X + a, 0, { color: C.dim, align: 'center', dy: 22, size: 12 });
          if (a <= s.theta) p.dot(X + a, Math.sin(a), { color: C.blue, r: 3 });
        });
        p.line(c, h, X + s.theta, h, { color: C.orange, width: 1, dash: [4, 4], alpha: 0.65 });
        p.path(MathX.linspace(0, s.theta, 240).map(a => [X + a, Math.sin(a)]), { color: C.blue, width: 3 });
        p.dot(X + s.theta, h, { color: C.orange, r: 5 });
      }
      p.dot(0, 0, { color: C.dim, r: 3 });
      p.dot(c, h, { color: C.blue, r: 6 });
      if (s.layer === 0) p.text('(1, 0)', 1, 0, { color: C.blue, dx: 12, dy: -16 });
    },
    readouts: [
      { label: 'θ (radians)', value: s => s.theta, digits: 6 },
      { label: 'arc length s = rθ, with r = 1', value: s => s.theta, digits: 6 },
      { label: 'horizontal coordinate cos θ', value: s => Math.cos(s.theta), digits: 6 },
      { label: 'height sin θ', value: s => Math.sin(s.theta), digits: 6 },
      { label: 'cos² θ + sin² θ', value: s => Math.cos(s.theta) ** 2 + Math.sin(s.theta) ** 2, digits: 6 }
    ],
    steps: [
      { title: 'Can a circle make a wave?', see: 'The blue circle has radius 1, and the blue point starts at (1, 0). The grey lines are the coordinate axes, and the grey dots mark quarter turns. If the point walks around the fixed circle, how will its height change?',
        say: 'The point starts one unit to the right of the origin, at height zero.',
        enter(api) { reset(api, 0, 0); } },
      { title: 'One radian is one radius of arc', see: 'The yellow arc grows as the blue point turns counterclockwise from θ = 0 to θ = 1. At the end its length is 1, equal to the radius; the yellow ring keeps that location marked. On this unit circle, arc length s equals the angle θ in radians.',
        say: 'One radian travels an arc as long as the radius.',
        enter(api) { reset(api, 0, 1); api.animate({ theta: 1 }, 1800, 'inOut'); } },
      { title: 'The lesson’s point at two radians', see: 'The blue point turns from θ = 1 to θ = 2. The teal horizontal segment is cos θ, and the orange vertical segment is sin θ. At the end cos θ ≈ −0.416147 and sin θ ≈ 0.909297: the point lies left of the vertical axis and above the horizontal axis.',
        say: 'At two radians, cosine is negative and sine is positive.',
        enter(api) { reset(api, 1, 2); api.animate({ theta: 2 }, 1600, 'inOut'); } },
      { title: 'Carry the height to the right', see: 'The right-hand graph has angle θ along its horizontal axis and height sin θ along its vertical axis, at the same scale as the circle. The orange dashed line carries the moving point’s height across; the blue trace records it. This walk starts at θ = 0 and ends at π/2, where the height is 1.',
        say: 'A quarter turn takes the sine from zero to one.',
        enter(api) { reset(api, 0, 3); api.animate({ theta: PI / 2 }, 2000, 'inOut'); } },
      { title: 'Back to the horizontal axis', see: 'The blue point moves from the top to the left of the circle, from θ = π/2 to θ = π. Its height falls from 1 to 0, so the blue sine trace falls too. The teal horizontal coordinate ends at −1; cosine and sine measure different coordinates.',
        say: 'At a half turn, cosine is minus one and sine is zero.',
        enter(api) { reset(api, PI / 2, 3); api.animate({ theta: PI }, 2000, 'inOut'); } },
      { title: 'A height can be negative', see: 'The blue point moves from θ = π to θ = 3π/2. It ends at (0, −1), and the orange height and blue trace extend below the horizontal axis. Reading sine as an unsigned length would lose this negative sign.',
        say: 'At three quarter turns, sine is minus one.',
        enter(api) { reset(api, PI, 3); api.animate({ theta: 3 * PI / 2 }, 2000, 'inOut'); } },
      { title: 'One turn traces one period', see: 'Watch a complete walk from θ = 0 to θ = 2π; the blue curve is y = sin θ. The point returns to (1, 0), while the graph records a whole turn. One further full turn repeats every height: sin(θ + 2π) = sin θ. Use Play to repeat the walk, or move the angle slider.',
        say: 'Sine of theta plus two pi equals sine of theta.',
        enter(api) { reset(api, 0, 3); api.animate({ theta: TAU }, 3600, 'inOut'); } }
    ],
    controls: [
      { key: 'theta', label: 'angle θ (radians)', min: 0, max: TAU, step: 0.001, digits: 6,
        change(api) { api.set({ layer: 3, playing: false }); } }
    ],
    tick(s, dt, api) { api.set({ theta: (s.theta + dt) % TAU, layer: 3 }); },
    predict: [
      { q: 'Before tracing a quarter turn: what is sin(π/2)?', answer: 1, tol: 0.005, digits: 0,
        explain: 'A quarter turn from (1, 0) ends at (0, 1). Sine is the height, so sin(π/2) = 1.',
        reveal(api) { reset(api, PI / 2, 3); } },
      { q: 'Before tracing three quarter turns: what is sin(3π/2)?', answer: -1, tol: 0.005, digits: 0,
        explain: 'Three quarter turns from (1, 0) end at (0, −1). Sine is the signed height, so sin(3π/2) = −1.',
        reveal(api) { reset(api, 3 * PI / 2, 3); } }
    ]
  });
})();
