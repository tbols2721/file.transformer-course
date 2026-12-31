/* Lesson 011: a product exposes roots; a cancellation retains the original domain. */
(function () {
  'use strict';
  const C = Viz.colors, num = (x, d = 2) => String(Number(x.toFixed(d))).replace('-', '−');
  const initial = { mode: 'polynomial', a: -2, b: -3, factors: false, signs: false, level: false, x: 1, approach: false, h: 1 };
  const coefficients = s => [s.a * s.b, -(s.a + s.b), 1];
  const value = (s, x) => MathX.polyval(coefficients(s), x);
  const factor = root => '(x ' + (root < 0 ? '+ ' : '− ') + num(Math.abs(root)) + ')';
  const expanded = s => 'x² ' + (-(s.a + s.b) < 0 ? '− ' : '+ ') + num(Math.abs(s.a + s.b)) + 'x ' + (s.a * s.b < 0 ? '− ' : '+ ') + num(Math.abs(s.a * s.b));
  const original = x => x === -2 || x === 3 ? 'undefined (denominator 0)' : num((x + 3) / (x + 2), 6);
  const shorter = x => x === -2 ? 'undefined (denominator 0)' : num((x + 3) / (x + 2), 6);
  function start(api, values) { api.set(Object.assign({}, initial, values)); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 12 }, state: initial,
    draw(p, s) {
      p.clear(); const bounds = p.bounds(), X = t => MathX.lerp(bounds.xmin, bounds.xmax, t), Y = t => MathX.lerp(bounds.ymin, bounds.ymax, t);
      const rational = s.mode === 'quotient', low = rational ? -5 : -((s.a - s.b) ** 2) / 4 - 0.6, high = rational ? 7 : 8;
      const at = x => X(0.10 + (x + 6) / 11 * 0.80), height = y => Y(0.42 + (y - low) / (high - low) * 0.46);
      const label = (str, x, y, color = C.text) => p.text(str, X(x), Y(y), { color, align: 'center', size: 14 });
      // Restrict paths to the graph panel; never join across a pole or an excluded input.
      function graph(f, lo, hi, color, dash = []) {
        const pts = MathX.linspace(lo, hi, 500).map(x => { const y = f(x); return isFinite(y) && y >= low && y <= high ? [at(x), height(y)] : null; });
        p.path(pts, { color, width: 2.5, dash });
      }
      p.line(at(-6), height(0), at(5), height(0), { color: C.dim, width: 1 });
      p.line(at(0), height(low), at(0), height(high), { color: C.dim, width: 1 });
      p.text('x', at(5), height(0), { color: C.dim, dx: 10 });
      p.text('y', at(0), height(high), { color: C.dim, dy: -10 });
      for (let x = -6; x <= 5; x++) p.line(at(x), height(0), at(x), height(0) - (Y(0.01) - Y(0)), { color: C.dim, width: 1 });
      if (!rational) {
        if (s.factors) { graph(x => x - s.a, -6, 5, C.teal, [5, 4]); graph(x => x - s.b, -6, 5, C.orange, [2, 4]); }
        graph(x => value(s, x), -6, 5, C.blue);
        label(factor(s.a) + factor(s.b) + ' = ' + expanded(s), 0.5, 0.95, C.blue);
        [s.a, s.b].forEach((r, i) => {
          p.dot(at(r), height(0), { color: C.yellow, r: 5 });
          p.text(num(r), at(r), height(0), { color: C.yellow, dy: i ? 20 : -20, align: 'center' });
        });
        if (s.signs) {
          const ends = [-6, ...Array.from(new Set([s.a, s.b])).sort((a, b) => a - b), 5];
          [x => x - s.a, x => x - s.b, x => value(s, x)].forEach((f, row) => {
            const y = Y(0.29 - row * 0.09), color = [C.teal, C.orange, C.yellow][row];
            p.text([factor(s.a), factor(s.b), 'product'][row], X(0.09), y, { color, size: 12, align: 'right', dx: -5 });
            for (let i = 0; i < ends.length - 1; i++) {
              const l = ends[i], r = ends[i + 1]; p.line(at(l), y, at(r), y, { color, width: 2 });
              p.text(f((l + r) / 2) > 0 ? '+' : '−', at((l + r) / 2), y, { color, dy: -11, align: 'center' });
            }
            (row === 0 ? [s.a] : row === 1 ? [s.b] : [s.a, s.b]).forEach(r => { p.dot(at(r), y, { color: C.bg, r: 8 }); p.text('0', at(r), y, { color, align: 'center', size: 12 }); });
          });
        }
        if (s.level) {
          p.line(at(-6), height(6), at(5), height(6), { color: C.yellow, dash: [4, 4], width: 1 });
          for (const r of [-5, 0]) { p.dot(at(r), height(6), { color: C.yellow }); p.text('(' + num(r) + ', 6)', at(r), height(6), { color: C.yellow, dy: -18, dx: 8 }); }
          label('a nonzero product need not have a factor equal to it', 0.5, 0.16, C.yellow);
        }
        if (!s.signs && !s.level) label('yellow dots: roots; graph height scale follows the roots', 0.5, 0.16, C.dim);
      } else {
        const f = x => (x + 3) / (x + 2);
        graph(f, -6, -2.001, C.blue); graph(f, -1.999, 2.999, C.blue); graph(f, 3.001, 5, C.blue);
        p.line(at(-2), height(low), at(-2), height(high), { color: C.dim, dash: [5, 4], width: 1 });
        // Cover the graph before drawing a hollow point, so no stroke fills the hole.
        p.dot(at(3), height(1.2), { color: C.bg, r: 8 }); p.dot(at(3), height(1.2), { color: C.yellow, ring: true, r: 8 });
        p.text('hole (3, 6/5)', at(3), height(1.2), { color: C.yellow, align: 'center', dy: -23 });
        p.text('x = −2', at(-2), height(high), { color: C.dim, dx: -10, align: 'right' });
        label('(x² − 9)/(x² − x − 6)', 0.5, 0.95, C.blue);
        label('= (x + 3)/(x + 2),  x ≠ 3 and x ≠ −2', 0.5, 0.30, C.yellow);
        const probe = (x, color) => {
          if (x === -2 || x === 3) return;
          const v = f(x), clipped = MathX.clamp(v, low, high);
          if (v < low || v > high) p.arrow(at(x), height(clipped + (v < low ? 0.9 : -0.9)), at(x), height(clipped), { color });
          else p.dot(at(x), height(v), { color, r: 5 });
        };
        if (s.approach) { probe(-2 - s.h, C.teal); probe(-2 + s.h, C.orange); label('teal: left of −2; orange: right of −2', 0.5, 0.20, C.dim); label('arrows mark outputs beyond the frame', 0.5, 0.10, C.dim); }
        else { probe(s.x, C.yellow); label('test x = ' + num(s.x) + ': original ' + original(s.x), 0.5, 0.18, C.yellow); }
      }
    },
    readouts: [
      { label: 'roots / exclusions', value: s => s.mode === 'polynomial' ? num(s.a) + ', ' + num(s.b) : '−2, 3' },
      { label: 'b, c', value: s => s.mode === 'polynomial' ? num(-s.a - s.b) + ', ' + num(s.a * s.b) : 'denom: −1, −6' },
      { label: 'test x', value: s => num(s.x) },
      { label: 'original value', value: s => s.mode === 'quotient' ? original(s.x).replace(' (denominator 0)', '') : num(value(s, s.x), 6) },
      { label: 'shorter value', value: s => s.mode === 'quotient' ? shorter(s.x).replace(' (denominator 0)', '') : '—' },
      { label: 'h / left / right', value: s => s.mode === 'quotient' && s.approach ? num(s.h, 3) + ' / ' + num(1 - 1 / s.h, 3) + ' / ' + num(1 + 1 / s.h, 3) : '—' }
    ],
    steps: [
      { title: 'What does factoring reveal?', see: 'The blue curve is the lesson’s x² + 5x + 6 = (x + 2)(x + 3). Its yellow dots meet the axis at −2 and −3. Why do the factors locate exactly the zeros of this product?', say: 'the factored and expanded forms give the same value at every real input.', enter(api) { start(api); } },
      { title: 'One zero factor is enough', see: 'The teal line is x + 2; the orange line is x + 3. Each line meets the axis where the blue product is zero. For real numbers a product is zero exactly when at least one factor is zero.', say: 'at negative two the first factor is zero, and at negative three the second is zero.', enter(api) { start(api, { factors: true }); } },
      { title: 'Read the signs between roots', see: 'Under the axis, teal and orange strips show the factor signs; yellow shows their product. Between −3 and −2 the factors have opposite signs, so the product is negative; outside those roots it is positive. The strips show signs, not heights.', say: 'opposite signs give a negative product, and equal signs give a positive product.', enter(api) { start(api, { factors: true, signs: true }); } },
      { title: 'Move a root and multiply back', see: 'The orange root moves from −3 to 3 while the teal root stays at −2. The blue polynomial becomes (x + 2)(x − 3) = x² − x − 6, the lesson’s second example. The expanded coefficients update with the roots; the graph height scale adjusts to keep its bottom visible.', say: 'the constants in the factors add to the middle coefficient and multiply to the constant term.', enter(api) { start(api, { factors: true, signs: true }); api.animate({ b: 3 }, 2400, 'inOut'); } },
      { title: 'A product equal to six is different', see: 'Return to the original blue polynomial and draw the yellow line y = 6. It meets the curve at x = −5 and x = 0; at 0 the factors are 2 and 3, and neither is 6. To use the zero-product property, rewrite the equation as x(x + 5) = 0.', say: 'a product equal to six does not force either factor to equal six.', enter(api) { start(api, { level: true }); } },
      { title: 'A quotient refuses two inputs', see: 'The blue graph now shows (x² − 9)/(x² − x − 6). Its denominator (x − 3)(x + 2) is zero at 3 and −2, so neither input has an output. A yellow hollow point marks the hole at 3; the grey dashed line marks the uncancelled denominator zero at −2.', say: 'record the excluded inputs before cancelling a common factor.', enter(api) { start(api, { mode: 'quotient', x: 1 }); } },
      { title: 'Cancellation keeps the hole', see: 'The yellow test point approaches x = 3 and ends at the hollow marker. Cancelling x − 3 leaves (x + 3)/(x + 2), which would give 6/5 = 1.2 at 3; the original expression still has no value there. The readouts show both answers so the extra input cannot slip back into the domain.', say: 'the shorter formula agrees with the original only on the original domain.', enter(api) { start(api, { mode: 'quotient', x: 1 }); api.animate({ x: 3 }, 2200, 'inOut'); } },
      { title: 'The other refusal grows without bound', see: 'Teal and orange probes approach −2 from opposite sides as h falls from 1 to 0.01. Their values are 1 − 1/h and 1 + 1/h, ending at −99 and 101; arrows mark outputs beyond the frame. As positive h tends to zero their magnitudes grow without bound, while the hole at 3 remains. Thus (x² − 9)/(x² − x − 6) = (x + 3)/(x + 2) only for x ≠ 3 and x ≠ −2.', say: 'a cancelled factor leaves a hole, and this uncancelled factor gives unbounded values nearby.', enter(api) { start(api, { mode: 'quotient', approach: true, x: -2 }); api.animate({ h: 0.01 }, 3000, 'inOut'); } }
    ],
    controls: [
      ...[['a', 'root of the teal factor'], ['b', 'root of the orange factor']].map(([key, label]) => ({ key, label, min: -4, max: 3, step: 0.1, digits: 1, change(api) { api.set({ mode: 'polynomial', factors: true, signs: true, level: false }); } })),
      { key: 'x', label: 'test input for the quotient', min: -5, max: 4, step: 0.1, digits: 1, change(api) { api.set({ mode: 'quotient', approach: false }); } },
      { key: 'h', label: 'distance h from −2 (both sides)', min: 0.01, max: 1, step: 0.01, digits: 2, change(api) { api.set({ mode: 'quotient', approach: true }); } }
    ],
    predict: [
      { q: 'By hand, what is (x + 2)(x + 3) at x = −2.5?', answer: -0.25, tol: 0.001, digits: 2, explain: '(−2.5 + 2)(−2.5 + 3) = (−0.5)(0.5) = −0.25.', reveal(api) { api.goto(2); api.set({ x: -2.5 }); } },
      { q: 'At the excluded input x = 3, what number would the shorter formula (x + 3)/(x + 2) give?', answer: 1.2, tol: 0.001, digits: 1, explain: '(3 + 3)/(3 + 2) = 6/5 = 1.2. The original expression has denominator zero there, so this is not its value.', reveal(api) { api.goto(6); } }
    ]
  });
})();
