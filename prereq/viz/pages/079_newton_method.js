/* Lesson 079: four tangents for x^2 - 2, a long step, a cubic cycle, and a refused zero slope. */
(function () {
  'use strict';
  const C = Viz.colors;
  const defaults = { example: 'square', start: 1, k: 0, tangent: false, motion: 0 };
  const coefficients = { square: [-2, 0, 1], cycle: [2, -2, 0, 1], flat: [-1, 0, 0, 1] };
  const derivatives = { square: [0, 2], cycle: [-2, 0, 3], flat: [0, 0, 3] };
  const names = { square: 'p(x) = x² − 2', cycle: 'p(x) = x³ − 2x + 2', flat: 'p(x) = x³ − 1' };
  const value = (s, x) => MathX.polyval(coefficients[s.example], x);
  const slope = (s, x) => MathX.polyval(derivatives[s.example], x);
  function root(s) {
    if (s.example === 'square') return Math.SQRT2;
    if (s.example === 'flat') return 1;
    let a = -2, b = -1;
    for (let i = 0; i < 60; i++) { const m = (a + b) / 2; if (value(s, m) > 0) b = m; else a = m; }
    return (a + b) / 2;
  }
  function data(s) {
    let x = s.start, previous = null, k = 0;
    for (; k < Math.round(s.k); k++) {
      const dp = slope(s, x); if (dp === 0) break;
      previous = x; x -= value(s, x) / dp;
    }
    const y = value(s, x), dp = slope(s, x), r = root(s);
    return { x, y, dp, k, previous, r, error: Math.abs(x - r), next: dp === 0 ? null : x - y / dp };
  }
  const enter = (api, values, animate) => {
    api.set(Object.assign({}, defaults, values));
    if (animate) api.animate({ motion: 1 }, 1600, 'inOut');
  };
  const explore = api => api.set({ tangent: true, motion: 1 });
  Viz.page({
    view: { xmin: 0.8, xmax: 1.7, ymin: -1.3, ymax: 0.8 },
    state: Object.assign({}, defaults),
    draw(p, s) {
      const d = data(s), cycle = s.example === 'cycle' && d.previous !== null;
      const xs = [d.x, d.r]; if (s.tangent && d.next !== null) xs.push(d.next);
      if (cycle) xs.push(d.previous);
      const lo = Math.min(...xs), hi = Math.max(...xs), span = Math.max(hi - lo, 1e-12);
      const ys = [0, d.y]; if (cycle) ys.push(value(s, d.previous));
      const low = Math.min(...ys), high = Math.max(...ys), height = Math.max(high - low, span);
      const v = { xmin: lo - 0.24 * span, xmax: hi + 0.24 * span, ymin: low - 0.4 * height, ymax: high + 0.4 * height };
      p.setView(v).clear();
      p.line(v.xmin, 0, v.xmax, 0, { color: C.dim, width: 1 });
      // Draw only the curve inside the changing window. Dense numeric axis ticks would all round alike at the final zoom.
      p.path(MathX.linspace(v.xmin, v.xmax, 260).map(x => {
        const y = value(s, x); return y < v.ymin || y > v.ymax ? null : [x, y];
      }), { color: C.blue, width: 3 });
      p.text(names[s.example], v.xmin + 0.05 * span, v.ymax - 0.12 * height, { color: C.blue, size: 15 });
      p.text('View zooms; readouts keep true coordinates', v.xmin + 0.05 * span, v.ymin + 0.03 * height, { color: C.dim, size: 12 });
      if (cycle) {
        p.line(d.previous, value(s, d.previous), d.x, 0, { color: C.pink, dash: [3, 5], width: 1.5 });
        p.line(d.previous, 0, d.previous, value(s, d.previous), { color: C.dim, dash: [3, 5], width: 1 });
        p.dot(d.previous, value(s, d.previous), { color: C.dim, r: 4, ring: true });
      }
      if (s.tangent) {
        if (d.next === null) {
          p.line(v.xmin + 0.05 * span, d.y, v.xmax - 0.05 * span, d.y, { color: C.pink, width: 2 });
          p.text('zero slope: no next iterate', (lo + hi) / 2, d.y, { color: C.pink, align: 'center', dy: 22, size: 12 });
        } else {
          const dx = d.next - d.x;
          p.line(d.x - 0.1 * dx, 1.1 * d.y, d.next + 0.1 * dx, -0.1 * d.y, { color: C.pink, width: 2, dash: [5, 4] });
          p.dot(MathX.lerp(d.x, d.next, s.motion), MathX.lerp(d.y, 0, s.motion), { color: C.yellow, r: 5 });
          if (s.motion === 1) p.dot(d.next, 0, { color: C.orange, r: 4 });
        }
      }
      p.dot(d.x, d.y, { color: C.teal, r: 5 });
      p.text('(xₖ, p(xₖ))', d.x, d.y, { color: C.teal, dx: 9, dy: d.y < 0 ? -17 : 17, size: 12 });
      p.line(d.x, 0, d.x, d.y, { color: C.teal, width: 1, dash: [2, 4] });
      p.dot(d.r, 0, { color: C.yellow, r: 8, ring: true });
      const together = s.tangent && d.next !== null && Math.abs(d.next - d.r) < 0.09 * span;
      p.text(together ? 'root / xₖ₊₁' : 'root', d.r, 0, { color: C.yellow, dy: -24, align: 'center', size: 12 });
      if (s.tangent && d.next !== null && !together) p.text('xₖ₊₁', d.next, 0, { color: C.orange, dy: 24, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'current iterate k', value: s => data(s).k, digits: 0 },
      { label: 'xₖ', value: s => data(s).x, digits: 15 },
      { label: 'p(xₖ)', value: s => data(s).y.toExponential(6) },
      { label: 'computed |xₖ − root|', value: s => data(s).error.toExponential(6) },
      { label: 'p′(xₖ)', value: s => data(s).dp, digits: 6 },
      { label: 'next iterate xₖ₊₁', value: s => data(s).next === null ? 'refused: zero derivative' : Viz.fmt(data(s).next, 15) },
      { label: '−log₁₀|error| (digits score)', value: s => data(s).error === 0 ? 'at floating-point precision' : -Math.log10(data(s).error), digits: 2 },
      { label: 'lesson’s exact xₖ when start = 1', value: s => s.example === 'square' && s.start === 1 ? ['1', '3/2', '17/12', '577/408', '665857/470832'][data(s).k] : 'different example or start' }
    ],
    steps: [
      { title: 'Can a straight line find a curved graph’s root?', see: 'The blue curve is the lesson’s p(x) = x² − 2, and the yellow ring marks its positive root √2. The teal point is the starting guess x₀ = 1 on the curve, where p(1) = −1. Can the slope at this point give a better guess?',
        say: 'I want the point where x squared minus two crosses zero.', enter(api) { enter(api, {}); } },
      { title: 'First tangent: from 1 to 3/2', see: 'The pink dashed line is the tangent at the teal point, with slope 2. The yellow marker follows it to the axis; the orange endpoint is x₁ = 3/2 = 1.500000000000000. This solves −1 + 2(x − 1) = 0, and overshoots the positive root.',
        say: 'the first tangent crosses the axis at three halves.', enter(api) { enter(api, { tangent: true }, true); } },
      { title: 'Second tangent: from 3/2 to 17/12', see: 'The window zooms to the next tangent, keeping the same blue polynomial. At x₁ = 3/2, the value is 1/4 and the slope is 3, so x₂ = 3/2 − 1/12 = 17/12. The orange crossing is closer to the yellow root ring.',
        say: 'three halves minus one twelfth is seventeen twelfths.', enter(api) { enter(api, { k: 1, tangent: true }, true); } },
      { title: 'Third tangent: from 17/12 to 577/408', see: 'The window zooms again; the pink tangent almost covers the blue curve. At x₂ = 17/12, the value is 1/144 and the slope is 17/6, so the step is −1/408 and x₃ = 577/408. The orange crossing and yellow root ring nearly overlap at this scale; their coordinates still differ.',
        say: 'the tangent removes the first order error, leaving a much smaller error.', enter(api) { enter(api, { k: 2, tangent: true }, true); } },
      { title: 'Fourth tangent: the fast local phase', see: 'At x₃ = 577/408 the value is 1/166464, so the step is −1/470832 and x₄ = 665857/470832. The first four updates share 0, 2, 5 and 11 decimal places with √2, respectively; use the k slider to inspect each result. Near this simple root, the digits score roughly doubles per step until floating-point precision limits it. The orange endpoint sits inside the yellow ring at this zoom.',
        say: 'near a simple root, the new error is proportional to the square of the old error.', enter(api) { enter(api, { k: 3, tangent: true }, true); } },
      { title: 'A nearly level tangent sends the guess far away', see: 'For the same quadratic, the start slider now gives x₀ = 0.050000000000000 and slope 0.100000. The exact tangent crossing is x₁ = 20.025, far beyond the root. The window widens and shows only the portion of the blue curve inside it. Positive starts still converge for this quadratic, but this step illustrates why a small slope can delay the fast local phase.',
        say: 'a small divisor can turn the correction into a very long step.', enter(api) { enter(api, { start: 0.05, tangent: true }, true); } },
      { title: 'The lesson’s cycle: a tangent can send you back', see: 'The polynomial changes to the lesson’s p(x) = x³ − 2x + 2. The faint pink tangent sends 0 to 1; the moving marker follows the next tangent from 1 back to 0. Since p(0) = 2 and p(1) = 1, neither endpoint is a root. This exact cycle never reaches the yellow root ring.',
        say: 'zero goes to one, then one goes to zero, and neither point is a root.',
        enter(api) { enter(api, { example: 'cycle', start: 0, k: 1, tangent: true }, true); } },
      { title: 'Zero slope means no Newton step', see: 'The final example is the lesson’s p(x) = x³ − 1 at x₀ = 0. The pink tangent is horizontal: p(0) = −1 and p′(0) = 0, so there is no next iterate. Newton’s formula xₖ₊₁ = xₖ − p(xₖ)/p′(xₖ) needs a nonzero derivative, and its quadratic convergence guarantee is local to a simple root.',
        say: 'root existence does not promise that Newton converges from every start.', enter(api) { enter(api, { example: 'flat', start: 0, tangent: true, motion: 1 }); } }
    ],
    controls: [
      { key: 'start', label: 'starting point x₀', min: 0, max: 2, step: 0.01, digits: 2, change: explore },
      { key: 'k', label: 'iterations before this tangent k', min: 0, max: 4, step: 1, change: explore },
      { key: 'example', label: 'polynomial', type: 'choice', options: [['square', 'x² − 2: the four steps'], ['cycle', 'x³ − 2x + 2: the cycle'], ['flat', 'x³ − 1: zero slope']],
        change(api) { api.set({ start: api.state.example === 'square' ? 1 : 0, k: 0, tangent: true, motion: 1 }); } }
    ],
    predict: [
      { q: 'For p(x) = x² − 2 from x₀ = 1, where does the first tangent cross the axis?', answer: 1.5, tol: 0.0005, digits: 6,
        explain: 'p(1) = −1 and p′(1) = 2, so x₁ = 1 − (−1)/2 = 3/2 = 1.5.', reveal(api) { enter(api, { tangent: true }, true); } },
      { q: 'For p(x) = x³ − 2x + 2 at x = 1, what is the next iterate?', answer: 0, tol: 0.0005, digits: 0,
        explain: 'p(1) = 1 and p′(1) = 1, so the next iterate is 1 − 1/1 = 0. The tangent closes the cycle.',
        reveal(api) { enter(api, { example: 'cycle', start: 0, k: 1, tangent: true }, true); } }
    ]
  });
})();
