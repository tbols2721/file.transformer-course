/* Lesson 049: f(x,y)=x²+y² on the feasible line h(x,y)=x+y−1=0. */
(function () {
  'use strict';
  const C = Viz.colors, f = (x, y) => x * x + y * y, K = 0.5;
  const point = s => [s.t, 1 - s.t], grad = s => point(s).map(x => 2 * x);
  const lambda = s => { const g = grad(s); return (g[0] + g[1]) / 2; };
  const angle = s => { const g = grad(s); return Math.atan2(Math.abs(g[0] - g[1]), g[0] + g[1]) * 180 / Math.PI; };
  const residual = s => { const g = grad(s), l = lambda(s); return Math.hypot(g[0] - l, g[1] - l); };
  function reset(api, t, constraint, arrows, active) { api.set({ t, constraint, arrows, active }); }
  function slide(api, from, to) { reset(api, from, true, true, true); api.animate({ t: to }, 2200, 'inOut'); }
  Viz.page({
    view: { xmin: -1.9, xmax: 2.9, ymin: -1.9, ymax: 2.9, equal: true },
    state: { t: 1, constraint: false, arrows: false, active: false },
    draw(p, s) {
      const [x, y] = point(s), g = grad(s), value = f(x, y);
      p.clear().grid({ step: 0.5 }).axes({ step: 1, xlabel: 'x', ylabel: 'y' });
      [0.5, 1, 1.6].forEach((level, i) => {
        p.segments(MathX.contourSegments(f, level, -1.4, 1.4, -1.4, 1.4, 100), { color: C.blue, width: 1, alpha: 0.5 });
        const theta = (3 + i) * Math.PI / 4, r = Math.sqrt(level);
        p.text('f = ' + level, r * Math.cos(theta), r * Math.sin(theta), { color: C.blue, dx: -8, dy: i === 0 ? -12 : 18, align: 'right', size: 12 });
      });
      p.dot(0, 0, { color: C.dim, r: 3 });
      if (!s.constraint) { p.text('unconstrained minimum', 0, 0, { color: C.dim, dx: 10, dy: 18 }); return; }
      if (s.active) p.segments(MathX.contourSegments(f, value, -1.4, 1.4, -1.4, 1.4, 120), { color: C.blue, width: 2.5 });
      p.line(-1.6, 2.6, 2.6, -1.6, { color: C.teal, width: 2 });
      p.text('h = x + y − 1 = 0', -1.4, 2.4, { color: C.teal, dx: 10, dy: -18 });
      if (s.arrows) {
        // The wider teal arrow stays visible as a border when the two gradients coincide.
        p.arrow(x, y, x + K, y + K, { color: C.teal, width: 7, head: 17 });
        p.arrow(x, y, x + K * g[0], y + K * g[1], { color: C.yellow, width: 2.5, head: 10 });
        p.text('∇h', x + K, y + K, { color: C.teal, dx: 10, dy: -18 });
        p.text('∇f', x + K * g[0], y + K * g[1], { color: C.yellow, dx: 10, dy: 18 });
      }
      p.dot(x, y, { color: C.white, r: 5 });
      p.text('P', x, y, { color: C.white, dx: -14, dy: 18, align: 'right' });
    },
    readouts: [
      { label: 'P = (t, 1 − t)', value: s => '(' + point(s).map(x => Viz.fmt(x, 2)).join(', ') + ')' },
      { label: 'f(P)', value: s => f(...point(s)), digits: 3 },
      { label: 'angle between ∇f and ∇h (degrees)', value: angle, digits: 2 },
      { label: 'best fit λ = (∇f·∇h)/(∇h·∇h)', value: lambda, digits: 3 },
      { label: 'leftover ‖∇f − λ∇h‖', value: residual, digits: 3 }
    ],
    steps: [
      { title: 'Where is the smallest allowed circle?', see: 'The blue circles are level curves of f(x,y) = x² + y²; the grey dot marks its unconstrained minimum. If we are allowed to move only on x + y = 1, which circle can we reach? Equal axis scales keep each circle round.',
        say: 'I must compare only points that obey the constraint.',
        enter(api) { reset(api, 1, false, false, false); } },
      { title: 'Put the point on the constraint', see: 'The teal line is h(x,y) = x + y − 1 = 0, and the white point P is (1, 0). The brighter blue circle through P has f = 1 and crosses the line. Moving toward the middle of the line lowers f, so P is not a constrained minimum.',
        say: 'A crossing leaves a feasible direction in which the objective decreases.',
        enter(api) { reset(api, 1, true, false, true); } },
      { title: 'Compare the two gradients', see: 'The yellow arrow is ∇f = (2, 0), perpendicular to the blue circle, and the teal arrow is ∇h = (1, 1), perpendicular to the line. Both arrows are drawn at half their true lengths, so their angle remains 45 degrees. They do not line up, and the objective gradient still has a component along the constraint.',
        say: 'Away from the minimum, the objective gradient has a part along the feasible line.',
        enter(api) { reset(api, 1, true, true, true); } },
      { title: 'Slide until the circle touches', see: 'P slides along the fixed teal line to (1/2, 1/2), and the bright blue circle shrinks to f = 1/2. At the end ∇f = ∇h = (1, 1), so the angle is zero and λ = 1. The yellow arrow lies inside the wider teal arrow; the coloured border keeps both visible. The circle touches the line without crossing it.',
        say: 'At the minimum the objective gradient is a multiple of the constraint gradient.',
        enter(api) { slide(api, 1, 0.5); } },
      { title: 'A fitted multiplier alone is not enough', see: 'P moves past the minimum to (0, 1), where the bright blue circle crosses the constraint again. The best fitting λ stays at 1 along this entire line, but the leftover ∇f − λ∇h is nonzero away from the midpoint. The yellow and teal arrows separate, so fitting a multiplier does not establish the multiplier equation.',
        say: 'A best fitting multiplier is exact only when its leftover is zero.',
        enter(api) { slide(api, 0.5, 0); } },
      { title: 'The equation identifies a candidate', see: 'Return to (1/2, 1/2), where the blue circle touches the teal line and ∇f = λ∇h with λ = 1. Here f(t,1−t) = 2(t−1/2)² + 1/2 proves that this candidate is the unique global constrained minimum. The multiplier equation alone is a necessary condition under the lesson’s regularity hypotheses; it does not classify every candidate.',
        say: 'The gradients line up at this candidate, and completing the square proves it is the minimum.',
        enter(api) { slide(api, 0, 0.5); } }
    ],
    controls: [
      { key: 't', label: 'position t on (t, 1 − t)', min: -0.25, max: 1.25, step: 0.01, digits: 2,
        change(api) { api.set({ constraint: true, arrows: true, active: true }); } },
      { type: 'button', label: 'Slide to the minimum', click(api) { slide(api, api.state.t, 0.5); } }
    ],
    predict: [
      { q: 'At t = 1/4, the feasible point is (1/4, 3/4). What is f there?', answer: 0.625, tol: 0.0005, digits: 3,
        explain: 'f = (1/4)² + (3/4)² = 1/16 + 9/16 = 10/16 = 5/8 = 0.625.',
        reveal(api) { reset(api, 0.25, true, true, true); } },
      { q: 'At (1/2, 1/2), solve ∇f = λ∇h with ∇f = (2x, 2y) and ∇h = (1, 1). What is λ?', answer: 1, tol: 0.005, digits: 0,
        explain: '∇f = (2 × 1/2, 2 × 1/2) = (1, 1). Thus (1, 1) = λ(1, 1), so λ = 1.',
        reveal(api) { reset(api, 0.5, true, true, true); } }
    ]
  });
})();
