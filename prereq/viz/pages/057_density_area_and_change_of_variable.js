/* Lesson 057: probability is area, including after a change of variable. */
(function () {
  'use strict';
  const C = Viz.colors, g = u => -Math.log1p(-u) / 2, densityY = y => 2 * Math.exp(-2 * y);
  const random = MathX.rng(57), samples = Array.from({ length: 200000 }, () => g(random()));
  const counts = Array(8).fill(0); samples.forEach(y => { if (y < 2) counts[Math.floor(y / 0.25)]++; });
  function model(s) {
    const transform = s.law === 'map', length = s.law === 'flat' ? 0.25 : s.law === 'triangle' ? 2 : 1;
    const a = MathX.clamp(Math.min(s.lo, s.hi), 0, transform ? 0.98 : 1) * length;
    const b = MathX.clamp(Math.max(s.lo, s.hi), 0, transform ? 0.99 : 1) * length;
    const f = x => s.law === 'triangle' ? x / 2 : 1 / length;
    const F = x => s.law === 'triangle' ? (x / 2) ** 2 : x / length;
    const dy = transform ? g(b) - g(a) : b - a, prob = F(b) - F(a);
    return { transform, length, a, b, f, F, prob, dy, average: dy > 1e-12 ? prob / dy : transform ? 2 * (1 - a) : f(a) };
  }
  const reset = (api, patch) => api.set(Object.assign({ law: 'flat', lo: 0.25, hi: 0.75, shade: 0, cdf: false, move: 0, hist: false, tangent: false, drag: '' }, patch));
  function layout(p, s) {
    const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, m = model(s);
    return { X: u => b.xmin + u * w, Y: v => b.ymin + v * h, w, h, span: m.transform ? 2.4 : m.length, m };
  }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { law: 'flat', lo: 0.25, hi: 0.75, shade: 0, cdf: false, move: 0, hist: false, tangent: false, drag: '' },
    draw(p, s) {
      const { X, Y, w, h, span, m } = layout(p, s), topScale = m.transform ? 0.13 : 0.25 / m.f(m.length);
      const xx = x => X(0.12 + 0.78 * x / span), yt = z => Y(0.61 + topScale * z), yb = z => Y(0.12 + (m.transform ? 0.13 : 0.25) * z);
      const label = (t, x, y, c, align) => p.text(t, X(x), Y(y), { color: c || C.text, size: 13, align: align || 'left' });
      const area = (a, b, f, yy, col, alpha) => p.path([[xx(a), yy(0)], ...MathX.linspace(a, b, 90).map(x => [xx(x), yy(f(x))]), [xx(b), yy(0)]], { close: true, fill: col, fillAlpha: alpha, width: 0 });
      p.clear();
      label(m.transform ? 'U uniform · pᵤ(u) = 1' : s.law === 'flat' ? 'p(x) = 4 on (0, 1/4)' : 'p(x) = x/2 on (0, 2)', 0.12, 0.94, C.blue);
      p.line(xx(0), yt(0), xx(span), yt(0), { color: C.dim, width: 1 });
      p.line(xx(0), yt(0), xx(0), yt(m.transform ? 2 : m.f(m.length)), { color: C.dim, width: 1 });
      label('0', 0.10, 0.56, C.dim); label(Viz.fmt(span, 2), 0.90, 0.56, C.dim, 'right');
      p.path(MathX.linspace(0, m.length, 100).map(x => [xx(x), yt(m.f(x))]), { color: C.blue, width: 3 });
      p.line(xx(m.length), yt(m.f(m.length)), xx(m.length), yt(0), { color: C.blue, width: 1, dash: [4, 4] });
      if (s.law === 'flat') {
        p.line(xx(0), yt(1), xx(span), yt(1), { color: C.dim, width: 1, dash: [4, 4] });
        p.text('height 1', xx(span), yt(1), { align: 'right', dy: -10, color: C.dim, size: 12 });
      }
      if (s.shade > 0) {
        area(m.a, m.b, m.f, yt, C.teal, 0.32 * s.shade);
        [m.a, m.b].forEach(x => { p.line(xx(x), yt(0), xx(x), yt(m.f(x)), { color: C.teal, width: 1 }); p.dot(xx(x), yt(0), { color: C.teal, ring: true, r: 7 }); });
      }
      if (s.cdf && !m.transform) {
        label('F(x) · height is accumulated probability', 0.12, 0.46, C.blue);
        p.line(xx(0), yb(0), xx(span), yb(0), { color: C.dim, width: 1 });
        p.path(MathX.linspace(0, m.length, 100).map(x => [xx(x), yb(m.F(x))]), { color: C.blue, width: 3 });
        [m.a, m.b].forEach(x => { p.line(xx(x), yt(0) - 0.02 * h, xx(x), yb(m.F(x)), { color: C.dim, dash: [3, 5], width: 1 }); p.dot(xx(x), yb(m.F(x)), { color: C.teal }); });
        p.line(X(0.94), yb(m.F(m.a)), X(0.94), yb(m.F(m.b)), { color: C.yellow, width: 5 });
        label('F(b) − F(a)', 0.91, 0.055, C.yellow, 'right');
        if (s.tangent) {
          const t = 1; p.line(xx(0.75), yb(m.F(t) - 0.25 * m.f(t)), xx(1.25), yb(m.F(t) + 0.25 * m.f(t)), { color: C.pink, width: 2 });
          p.dot(xx(t), yb(m.F(t)), { color: C.pink });
        }
      }
      if (m.transform) {
        label('Y = −ln(1 − U)/2 · pᵧ(y) = 2 exp(−2y)', 0.12, 0.47, C.orange);
        p.line(xx(0), yb(0), xx(span), yb(0), { color: C.dim, width: 1 });
        label('0', 0.10, 0.065, C.dim); label('2.40', 0.90, 0.065, C.dim, 'right');
        if (s.hist) counts.forEach((n, k) => p.rect(xx(k * 0.25), yb(0), 0.78 * w * 0.25 / span, 0.13 * h * n / samples.length / 0.25, { color: C.dim, fill: C.dim, fillAlpha: 0.28, width: 1 }));
        p.path(MathX.linspace(0, span, 150).map(y => [xx(y), yb(densityY(y))]), { color: C.orange, width: 3 });
        area(g(m.a), g(m.b), densityY, yb, C.orange, 0.25 * s.move);
        const width = MathX.lerp(m.b - m.a, m.dy, s.move), height = width > 1e-12 ? m.prob / width : 0;
        p.rect(xx(MathX.lerp(m.a, g(m.a), s.move)), Y(MathX.lerp(0.61, 0.12, s.move)), 0.78 * w * width / span, 0.13 * h * height, { color: C.yellow, fill: C.yellow, fillAlpha: 0.12, width: 2 });
      }
    },
    init(api) {
      api.plot.onDrag((x, y, phase) => {
        if (phase === 'up') { api.set({ drag: '' }); return; }
        const { X, Y, span, m } = layout(api.plot, api.state), at = v => X(0.12 + 0.78 * v / span);
        if (phase === 'down') {
          const distance = v => Math.hypot(api.plot.sx(x) - api.plot.sx(at(v)), api.plot.sy(y) - api.plot.sy(Y(0.61)));
          const key = distance(m.a) < distance(m.b) ? 'lo' : 'hi';
          if (Math.min(distance(m.a), distance(m.b)) > 24) return;
          api.set({ drag: key, shade: 1 });
        }
        if (!api.state.drag) return;
        const fraction = (x - X(0.12)) / (X(0.90) - X(0.12)) * span / m.length;
        const key = api.state.drag, limit = m.transform ? 0.99 : 1;
        api.set({ [key]: MathX.clamp(fraction, key === 'hi' ? api.state.lo : 0, key === 'lo' ? api.state.hi : limit) });
      });
    },
    readouts: [
      { label: 'source interval [a, b]', value: s => { const m = model(s); return [m.a, m.b].map(x => Viz.fmt(x, 6)).join(', '); } },
      { label: 'probability = F(b) − F(a)', value: s => model(s).prob, digits: 6 },
      { label: 'source CDF heights F(a), F(b)', value: s => { const m = model(s); return [m.F(m.a), m.F(m.b)].map(x => Viz.fmt(x, 6)).join(', '); } },
      { label: 'dy = g(b) − g(a)', value: s => model(s).transform ? model(s).dy : '—', digits: 6 },
      { label: 'mapped strip average height = du/dy', value: s => model(s).transform ? model(s).average : '—', digits: 6 },
      { label: 'histogram area shown (0 ≤ y < 2)', value: s => s.hist ? counts.reduce((a, b) => a + b, 0) / samples.length : '—', digits: 6 }
    ],
    steps: [
      { title: 'Can a density be taller than one?', see: 'The blue density has height 4 on an interval of width 1/4. The grey dashed line marks height 1. Can the blue curve still describe a probability law?', say: 'a density is a height, and a probability is an area.', enter(api) { reset(api); } },
      { title: 'Measure the shaded area', see: 'The teal interval runs from 1/16 to 3/16, so its width is 1/8. Height 4 times width 1/8 gives probability 1/2. Drag either ring on the upper baseline to change an endpoint; the whole support still has area 1.', say: 'four times one eighth is one half.', enter(api) { reset(api); api.animate({ shade: 1 }, 1000, 'inOut'); } },
      { title: 'The same probability is a CDF difference', see: 'The lower blue line is the CDF, F(x) = 4x inside the support. Its teal dots have heights 1/4 and 3/4; the yellow vertical segment is their difference, 1/2. Density and CDF panels have separate vertical scales.', say: 'area between the endpoints equals the difference of the cumulative heights.', enter(api) { reset(api, { cdf: true, shade: 1 }); } },
      { title: 'A curved CDF, and its slope', see: 'Switch to the lesson’s blue density p(x) = x/2 on (0, 2), with F(x) = x²/4. Between 1/2 and 3/2 the teal area is 9/16 − 1/16 = 1/2. The pink tangent at x = 1 has slope 1/2, the density there; subtracting density heights would give 1/2 − 1/4 = 1/4 for (1/2, 1], while the correct CDF difference is 3/16.', say: 'where the density is continuous, it is the slope of the cumulative distribution.', enter(api) { reset(api, { law: 'triangle', shade: 1, cdf: true, tangent: true }); } },
      { title: 'Carry a strip through the lesson’s map', see: 'Switch to uniform U and Y = −ln(1 − U)/2. The teal source strip spans 0.1 to 0.2; its yellow rectangle moves to the orange density below and changes width while keeping area 0.1. These panels use identical horizontal and vertical scales; the rectangle’s final height is the average density across the mapped interval.', say: 'the same event keeps its probability when its coordinate changes.', enter(api) { reset(api, { law: 'map', lo: 0.1, hi: 0.2, shade: 1 }); api.animate({ move: 1 }, 2200, 'inOut'); } },
      { title: 'Equal input widths can stretch differently', see: 'The source strip moves to 0.8 through 0.9, still with probability 0.1. The mapped yellow rectangle becomes wider and lower. For a finite strip its exact height is du/dy; in the limit this becomes pᵧ(g(u)) = 1/g′(u) = 2(1 − u).', say: 'divide density by the local stretch to preserve probability.', enter(api) { reset(api, { law: 'map', lo: 0.1, hi: 0.2, shade: 1, move: 1 }); api.animate({ lo: 0.8, hi: 0.9 }, 2200, 'inOut'); } },
      { title: 'Compare with a fixed sample', see: 'Grey bars show a fixed seeded histogram of transformed uniform samples beneath the orange density. Each height is the fraction in its bin divided by its width. The histogram ends at y = 2 and uses all draws in its denominator, so its shown area is less than 1; sampling noise remains.', say: 'a histogram estimates average density over a bin.', enter(api) { reset(api, { law: 'map', lo: 0.8, hi: 0.9, shade: 1, move: 1, hist: true }); } },
      { title: 'Area is the quantity that survives', see: 'The strip narrows from (0.8, 0.9) to (0.8, 0.81). Its average mapped height approaches the local density at g(0.8). The rule pᵧ(y) = pᵤ(h(y)) |h′(y)| preserves interval probability; it needs a differentiable inverse, and this map excludes u = 1.', say: 'a change of variable changes widths and heights together, while keeping probability.', enter(api) { reset(api, { law: 'map', lo: 0.8, hi: 0.9, shade: 1, move: 1, hist: true }); api.animate({ hi: 0.81 }, 1800, 'inOut'); } }
    ],
    controls: [
      { key: 'lo', label: 'left end as a fraction of source support', min: 0, max: 0.98, step: 0.005, digits: 3, change(api) { api.set({ lo: Math.min(api.state.lo, api.state.hi), shade: 1 }); } },
      { key: 'hi', label: 'right end as a fraction of source support (map ≤ 0.99)', min: 0, max: 1, step: 0.005, digits: 3, change(api) { api.set({ hi: Math.max(api.state.lo, Math.min(api.state.hi, api.state.law === 'map' ? 0.99 : 1)), shade: 1 }); } },
      { key: 'law', label: 'lesson example', type: 'choice', options: [['flat', 'height 4 on (0, 1/4)'], ['triangle', 'density x/2 on (0, 2)'], ['map', 'uniform U → exponential Y']], change(api) { reset(api, { law: api.state.law, lo: 0.25, hi: 0.75, shade: 1, cdf: true, move: 1, hist: api.state.law === 'map' }); } }
    ],
    predict: [
      { q: 'The flat density is 4 on (0, 1/4). What is the probability between 1/16 and 3/16?', answer: 0.5, tol: 0.0000005, digits: 6, explain: '4 × (3/16 − 1/16) = 4 × 1/8 = 1/2.', reveal(api) { reset(api, { shade: 1, cdf: true }); } },
      { q: 'Under Y = −ln(1 − U)/2, what is P(0 < Y ≤ ln 2) for uniform U on (0, 1)?', answer: 0.75, tol: 0.0000005, digits: 6, explain: 'The inverse gives U ≤ 1 − exp(−2 ln 2) = 1 − 1/4 = 3/4.', reveal(api) { reset(api, { law: 'map', lo: 0, hi: 0.75, shade: 1, move: 1 }); } }
    ]
  });
})();
