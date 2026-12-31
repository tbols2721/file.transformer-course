/* Lesson 041: one activation, its tangent, and its derivative at the same input. */
(function () {
  'use strict';
  const C = Viz.colors, sigmoid = x => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
  // The kit has the normal density but no CDF. Simpson integration supplies Phi on the plotted interval.
  function Phi(x) {
    const n = 320, h = x / n;
    let total = MathX.normalPdf(0, 0, 1) + MathX.normalPdf(x, 0, 1);
    for (let k = 1; k < n; k++) total += (k % 2 ? 4 : 2) * MathX.normalPdf(k * h, 0, 1);
    return MathX.clamp(0.5 + h * total / 3, 0, 1);
  }
  const functions = {
    sigmoid: { name: 'sigmoid σ', f: sigmoid, d: x => { const s = sigmoid(x); return s * (1 - s); }, range: [-0.2, 1.2] },
    tanh: { name: 'tanh', f: Math.tanh, d: x => 1 - Math.tanh(x) ** 2, range: [-1.2, 1.2] },
    softplus: { name: 'softplus', f: x => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x))), d: sigmoid, range: [-1, 11] },
    relu: { name: 'ReLU', f: x => Math.max(0, x), d: x => x === 0 ? null : x > 0 ? 1 : 0, range: [-1, 11] },
    gelu: { name: 'GELU', f: x => x * Phi(x), d: x => Phi(x) + x * MathX.normalPdf(x, 0, 1), range: [-1, 11] }
  };
  const samples = MathX.linspace(-10, 10, 401);
  const curves = Object.fromEntries(Object.entries(functions).map(([k, f]) => [k, samples.map(x => [x, f.f(x), f.d(x)])]));
  const fmt = x => Viz.fmt(x, 6).replace(/-/g, '−');
  function identity(s) {
    const f = functions[s.kind], x = s.x, y = f.f(x), d = f.d(x);
    if (s.kind === 'relu') return d === null ? 'undefined: left slope 0, right slope 1' : (x < 0 ? 'x < 0: slope = 0' : 'x > 0: slope = 1');
    if (s.kind === 'sigmoid') return 'σ(1 − σ) ≈ ' + fmt(y) + ' × ' + fmt(1 - y) + ' ≈ ' + fmt(d);
    if (s.kind === 'tanh') return '1 − tanh²x ≈ 1 − (' + fmt(y) + ')² ≈ ' + fmt(d);
    if (s.kind === 'softplus') return 's′(x) = σ(x) ≈ ' + fmt(d);
    return 'Φ + xφ ≈ ' + fmt(Phi(x)) + ' + (' + fmt(x) + ') × ' + fmt(MathX.normalPdf(x, 0, 1)) + ' ≈ ' + fmt(d);
  }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { kind: 'sigmoid', x: 0, slope: false },
    draw(p, s) {
      const b = p.bounds(), X = t => b.xmin + t * (b.xmax - b.xmin), Y = t => b.ymin + t * (b.ymax - b.ymin);
      const f = functions[s.kind], range = f.range, fx = f.f(s.x), slope = f.d(s.x);
      const xx = x => X(0.10 + 0.82 * (x + 10) / 20);
      const top = y => Y(0.56 + 0.31 * (y - range[0]) / (range[1] - range[0]));
      const bottom = y => Y(0.12 + 0.28 * (y + 0.2) / 1.5);
      const label = (t, x, y, color, align) => p.text(t, X(x), Y(y), { color, size: 14, align: align || 'left' });
      p.clear();
      label(f.name + ' · f(x)', 0.10, 0.95, C.blue);
      label('vertical range ' + range.map(text => String(text).replace('-', '−')).join(' to '), 0.92, 0.95, C.dim, 'right');
      p.line(xx(-10), top(0), xx(10), top(0), { color: C.axis, width: 1 });
      p.line(xx(0), top(range[0]), xx(0), top(range[1]), { color: C.grid, width: 1 });
      p.path(curves[s.kind].map(([x, y]) => [xx(x), top(y)]), { color: C.blue, width: 3 });
      p.dot(xx(s.x), top(fx), { color: C.blue, r: 5 });
      if (s.slope) {
        label('derivative · f′(x)', 0.10, 0.47, C.orange);
        label('vertical range −0.2 to 1.3', 0.92, 0.47, C.dim, 'right');
        p.line(xx(-10), bottom(0), xx(10), bottom(0), { color: C.axis, width: 1 });
        p.line(xx(0), bottom(-0.2), xx(0), bottom(1.3), { color: C.grid, width: 1 });
        if (s.kind === 'relu') {
          p.line(xx(-10), bottom(0), xx(0), bottom(0), { color: C.orange, width: 3 });
          p.line(xx(0), bottom(1), xx(10), bottom(1), { color: C.orange, width: 3 });
          [0, 1].forEach(y => { p.dot(xx(0), bottom(y), { color: C.bg, r: 6 }); p.dot(xx(0), bottom(y), { color: C.orange, r: 6, ring: true }); });
        } else p.path(curves[s.kind].map(([x, , d]) => [xx(x), bottom(d)]), { color: C.orange, width: 3 });
        const a = Math.max(-10, s.x - 1), z = Math.min(10, s.x + 1);
        if (slope !== null) {
          const ends = [a, z].map(t => [t, fx + slope * (t - s.x)]);
          ends.forEach(pt => { if (pt[1] < range[0] || pt[1] > range[1]) { pt[1] = MathX.clamp(pt[1], ...range); pt[0] = s.x + (pt[1] - fx) / slope; } });
          p.line(xx(ends[0][0]), top(ends[0][1]), xx(ends[1][0]), top(ends[1][1]), { color: C.yellow, width: 3 });
          p.line(xx(s.x), top(fx), xx(s.x), bottom(slope), { color: C.dim, dash: [3, 5], width: 1 });
          p.dot(xx(s.x), bottom(slope), { color: C.yellow, r: 6 });
        } else {
          p.line(xx(-1), top(0), xx(0), top(0), { color: C.yellow, width: 4, dash: [4, 4] });
          p.line(xx(0), top(0), xx(1), top(1), { color: C.yellow, width: 4, dash: [4, 4] });
          label('at the kink: no derivative', 0.92, 0.08, C.yellow, 'right');
        }
      }
      [-10, 0, 10].forEach(x => p.text(String(x).replace('-', '−'), xx(x), Y(0.04), { color: C.dim, align: 'center', size: 12 }));
      label('shared input x', 0.10, 0.08, C.dim);
    },
    readouts: [
      { label: 'input x', value: s => s.x, digits: 6 },
      { label: 'function f(x)', value: s => functions[s.kind].f(s.x), digits: 6 },
      { label: 'slope f′(x)', value: s => s.slope ? (functions[s.kind].d(s.x) === null ? 'undefined at the kink' : fmt(functions[s.kind].d(s.x))) : 'add the tangent in the next step' },
      { label: 'identity (rounded values)', value: s => s.slope ? identity(s) : 'predict the slope first' }
    ],
    steps: [
      { title: 'How steep is the activation here?', see: 'The blue curve is the logistic sigmoid, and the blue dot marks input x = 0. Its output is 0.500000. What slope should a tangent have here?', say: 'The output tells me the height; the derivative will tell me the slope.',
        enter(api) { api.set({ kind: 'sigmoid', x: 0, slope: false }); } },
      { title: 'Put the slope below the point', see: 'The yellow line is the tangent to the blue function, and the orange curve below is its derivative. At x = 0, σ(1 − σ) = 0.5 × 0.5 = 0.250000, the yellow dot’s height below. Both panels share the input axis; each has its own labelled vertical scale.', say: 'Sigma times one minus sigma is the sigmoid slope.',
        enter(api) { api.set({ kind: 'sigmoid', x: 0, slope: true }); } },
      { title: 'The tangent follows the input', see: 'The input moves from 0 to 2 while the function stays fixed. At the end, the sigmoid output rounds to 0.880797 and its slope to 0.104994. The yellow tangent gets flatter as its matching dot falls on the orange derivative curve.', say: 'At two the sigmoid is higher, but its slope is smaller.',
        enter(api) { api.set({ kind: 'sigmoid', x: 0, slope: true }); api.animate({ x: 2 }, 2000, 'inOut'); } },
      { title: 'Saturation is a small slope', see: 'The input moves from 2 to 10, where the output rounds to 0.999955 and the slope to 0.000045. Both are rounded values: the exact output is below 1 and the exact slope is positive. Move the slider to the negative side to see the other flat tail.', say: 'A saturated sigmoid still changes, but its slope is small.',
        enter(api) { api.set({ kind: 'sigmoid', x: 2, slope: true }); api.animate({ x: 10 }, 2600, 'inOut'); } },
      { title: 'Tanh saturates too', see: 'The blue curve changes to tanh and the input moves from 0 to 3. The identity is 1 − tanh²x: the slope starts at 1 and ends at 0.009866 when rounded. Its two tails flatten, as the sigmoid’s do.', say: 'One minus the square of tanh gives its slope.',
        enter(api) { api.set({ kind: 'tanh', x: 0, slope: true }); api.animate({ x: 3 }, 2400, 'inOut'); } },
      { title: 'Softplus has a sigmoid for its derivative', see: 'The blue curve is now softplus, ln(1 + eˣ). At x = 0 its height rounds to 0.693147, and the yellow slope dot is exactly at 0.5. The orange derivative is the sigmoid, so the positive tail’s slope tends to 1.', say: 'The derivative of softplus is the sigmoid.',
        enter(api) { api.set({ kind: 'softplus', x: 0, slope: true }); } },
      { title: 'ReLU has no tangent at its kink', see: 'The blue ReLU point moves from x = −2 to x = 0. At the kink, the yellow dashed pieces have left slope 0 and right slope 1, and the orange open circles leave the derivative undefined there. A software convention at zero does not make the two one-sided slopes equal.', say: 'ReLU has no derivative at zero because its one-sided slopes differ.',
        enter(api) { api.set({ kind: 'relu', x: -2, slope: true }); api.animate({ x: 0 }, 2200, 'inOut'); } },
      { title: 'A slope can be negative', see: 'The blue GELU is xΦ(x), and the orange derivative is Φ(x) + xφ(x), using the lesson’s stated fact Φ′ = φ. At x = −2 the slope rounds to −0.085232, so the yellow tangent tilts down. For every smooth choice here, the tangent’s slope equals the derivative curve’s height at the same x.', say: 'Capital phi plus x times small phi is the GELU slope.',
        enter(api) { api.set({ kind: 'gelu', x: 0, slope: true }); api.animate({ x: -2 }, 2200, 'inOut'); } }
    ],
    controls: [
      { key: 'kind', label: 'activation function', type: 'choice', options: Object.entries(functions).map(([k, f]) => [k, f.name]), change(api) { api.set({ slope: true }); } },
      { key: 'x', label: 'input x', min: -10, max: 10, step: 0.05, digits: 2, change(api) { api.set({ slope: true }); } }
    ],
    predict: [
      { q: 'At x = 0 the sigmoid output is 1/2. What is its slope σ(1 − σ)?', answer: 0.25, tol: 0.0005, digits: 6,
        explain: '(1/2) × (1 − 1/2) = (1/2) × (1/2) = 1/4.', reveal(api) { api.set({ kind: 'sigmoid', x: 0, slope: true }); } },
      { q: 'At x = −(ln 3)/2, tanh x = −1/2. What slope does 1 − tanh²x give?', answer: 0.75, tol: 0.0005, digits: 6,
        explain: '1 − (−1/2)² = 1 − 1/4 = 3/4. The square matters even when the output is negative.', reveal(api) { api.set({ kind: 'tanh', x: -Math.log(3) / 2, slope: true }); } }
    ]
  });
})();
