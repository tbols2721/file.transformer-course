/* DOC01: the seven-row trace at (2,5), seeded in the x1 direction. */
(function () {
  'use strict';
  const C = Viz.colors, f = x => Math.log(x) + 5 * x - Math.sin(5);
  const pairs = [[2, 1], [5, 0]];
  pairs.push([Math.log(pairs[0][0]), pairs[0][1] / pairs[0][0]]);
  pairs.push([pairs[0][0] * pairs[1][0], pairs[0][1] * pairs[1][0] + pairs[0][0] * pairs[1][1]]);
  pairs.push([Math.sin(pairs[1][0]), Math.cos(pairs[1][0]) * pairs[1][1]]);
  pairs.push([pairs[2][0] + pairs[3][0], pairs[2][1] + pairs[3][1]]);
  pairs.push([pairs[5][0] - pairs[4][0], pairs[5][1] - pairs[4][1]]);
  const names = ['v₋₁ = x₁', 'v₀ = x₂', 'v₁ = ln v₋₁', 'v₂ = v₋₁ × v₀', 'v₃ = sin v₀', 'v₄ = v₁ + v₂', 'v₅ = v₄ − v₃'];
  const values = pairs.map(p => p[0]), dots = pairs.map(p => p[1]), slope = dots[6];
  const rules = ['seed: ẋ₁ = 1', 'seed: ẋ₂ = 0', 'v̇₁ = 1 / 2 = 0.5', 'v̇₂ = 1 × 5 + 2 × 0 = 5', 'v̇₃ = 0 × cos(5) = 0', 'v̇₄ = 0.5 + 5 = 5.5', 'v̇₅ = 5.5 − 0 = 5.5'];
  const count = s => MathX.clamp(Math.floor(s.cursor + 1e-9), 0, 14), fmt = n => MathX.fmt(n, 6).replace('-', '−');
  const base = { cursor: 0, graph: false, secant: false, residual: false, h: 0.8 };
  function enter(api, from, to, extra) {
    api.set(Object.assign({}, base, { cursor: from }, extra));
    if (to !== from) api.animate({ cursor: to }, 1800, 'inOut');
  }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: Object.assign({}, base),
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin;
      const X = u => b.xmin + W * u, Y = v => b.ymin + H * v;
      // Every table lookup uses the rounded, bounded cursor, including during animation.
      const n = count(s), current = MathX.clamp(Math.floor((n - 1) / 2), 0, 6), right = s.graph ? 0.52 : 0.92;
      for (let i = 0; i < 7; i++) {
        const y = 0.86 - i * 0.108, primal = n >= 2 * i + 1, tangent = n >= 2 * i + 2;
        if (i < 6) p.arrow(X(0.10), Y(y - 0.037), X(0.10), Y(y - 0.071), { color: C.dim, width: 1 });
        p.rect(X(0.06), Y(y - 0.037), W * (right - 0.06), H * 0.074, { color: i === current && n ? C.yellow : C.blue, fill: C.panel, fillAlpha: 1, width: 1 });
        const pair = primal ? '   ' + fmt(values[i]) + (tangent ? ' + ' + fmt(dots[i]) + 'ε' : '') : '';
        p.text(names[i] + pair, X(0.075), Y(y), { color: tangent ? C.teal : C.blue, size: s.graph ? 12 : 15 });
      }
      p.text(n ? rules[current] : 'f(x₁,x₂) = ln x₁ + x₁x₂ − sin x₂', X(0.06), Y(0.10), { color: C.yellow, size: 14 });
      if (!s.graph) return;
      // A separate graph panel uses actual x and y coordinates; only its position comes from the frame.
      const gx = x => X(0.61 + (x - 1) / 2.2 * 0.31), lo = s.residual ? -0.22 : 5, hi = s.residual ? 0.15 : 19;
      const gy = y => Y(0.22 + (y - lo) / (hi - lo) * 0.65), tangent = x => f(2) + slope * (x - 2);
      const subtract = x => s.residual ? tangent(x) : 0, sec = MathX.secantSlope(f, 2, s.h);
      const curve = g => MathX.linspace(1, 3.2, 100).map(x => [gx(x), gy(g(x) - subtract(x))]);
      p.line(gx(1), gy(lo), gx(3.2), gy(lo), { color: C.dim, width: 1 });
      p.line(gx(1), gy(lo), gx(1), gy(hi), { color: C.dim, width: 1 });
      p.path(curve(tangent), { color: C.pink, width: 2 });
      p.path(curve(f), { color: C.blue, width: 3 });
      p.dot(gx(2), gy(f(2) - subtract(2)), { color: C.yellow });
      if (s.secant) {
        p.path(curve(x => f(2) + sec * (x - 2)), { color: C.orange, dash: [5, 4], width: 2 });
        p.dot(gx(2 + s.h), gy(f(2 + s.h) - subtract(2 + s.h)), { color: C.orange });
      }
      p.text('x₁: 1 → 3.2', gx(2.1), Y(0.16), { color: C.dim, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'completed slots / 14', value: s => count(s), digits: 0 },
      { label: 'current primal', value: s => count(s) ? values[MathX.clamp(Math.floor((count(s) - 1) / 2), 0, 6)] : 'not evaluated', digits: 6 },
      { label: 'current ε coefficient', value: s => count(s) && count(s) % 2 === 0 ? dots[MathX.clamp(count(s) / 2 - 1, 0, 6)] : 'next slot', digits: 6 },
      { label: 'graph ordinate', value: s => s.residual ? 'g(x₁) − tangent(x₁)' : 'g(x₁) = f(x₁,5)' },
      { label: 'graph vertical limits', value: s => s.residual ? '−0.22 to 0.15' : '5 to 19' },
      { label: 'AD slope ∂f/∂x₁', value: s => count(s) === 14 ? slope : 'finish the trace', digits: 6 },
      { label: 'secant slope', value: s => s.secant ? MathX.secantSlope(f, 2, s.h) : 'hidden', digits: 6 },
      { label: 'secant slope − AD slope', value: s => s.secant ? MathX.secantSlope(f, 2, s.h) - slope : 'hidden', digits: 6 }
    ],
    steps: [
      { title: 'Can a trace carry a slope?', see: 'Each blue box names one row of the evaluation trace; the grey arrows give evaluation order, not data dependencies. Can the same pass also compute a slope? The point stays at (2,5), and only the first input has a nonzero seed.',
        say: 'a trace stores intermediate values without expanding the whole formula.', enter(api) { enter(api, 0, 0); } },
      { title: 'Put a pair on each input', see: 'Each input box first receives its value, then its ε coefficient. The teal pairs are 2 + 1ε and 5 + 0ε: the seed is (1,0). Epsilon is a formal symbol with ε² = 0, not a small real step.',
        say: 'one seed asks how the output changes when only the first input moves.', enter(api) { enter(api, 0, 4); } },
      { title: 'The logarithm uses its local rule', see: 'The next box receives ln 2, then the tangent 1/2 = 0.5. The yellow arithmetic reads the input pair already stored above it. No later row is needed.',
        say: 'the logarithm divides the input tangent by the input value.', enter(api) { enter(api, 4, 6); } },
      { title: 'Multiply pairs', see: 'The product box receives 10, then 1 × 5 + 2 × 0 = 5. The yellow line shows both terms of the product rule. Multiplying only the two tangents would give the wrong answer.',
        say: 'the tangent of a product is tangent times value plus value times tangent.', enter(api) { enter(api, 6, 8); } },
      { title: 'A fixed input has zero tangent', see: 'The sine box receives sin 5, then 0 × cos 5 = 0. Its primal is negative, but its tangent is zero because the second input stays fixed. The teal pair stores both facts.',
        say: 'a nonzero value can have a zero response to the chosen input direction.', enter(api) { enter(api, 8, 10); } },
      { title: 'Add, then subtract', see: 'The last two boxes combine the stored pairs in order. The output is 11.652071 + 5.500000ε at the displayed precision. Its ε coefficient is the partial derivative, 5.5.',
        say: 'the output tangent is five point five, computed in the same forward pass.', enter(api) { enter(api, 10, 14); } },
      { title: 'Read the coefficient as a slope', see: 'Beside the completed trace, the blue curve is g(x₁) = f(x₁,5). The yellow point marks x₁ = 2; the pink tangent has slope 5.5. The graph axes have different scales, so read slope from the numbers rather than the angle.',
        say: 'the epsilon coefficient is the slope of the tangent to this input slice.', enter(api) { enter(api, 14, 14, { graph: true }); } },
      { title: 'A finite difference needs a second point', see: 'The orange dashed secant joins the fixed yellow point to the orange point a distance h away. Here the tangent is subtracted from every ordinate, exposing the gap hidden in the original graph; the pink tangent becomes horizontal. As h shrinks, the secant slope approaches 5.5, while the AD result never uses h. Toggle the subtraction to see the original graph.',
        say: 'the output epsilon coefficient is the partial derivative; a finite difference estimates it from a second point.',
        enter(api) { enter(api, 14, 14, { graph: true, secant: true, residual: true }); api.animate({ h: 0.1 }, 2600, 'inOut'); } }
    ],
    controls: [
      { key: 'cursor', label: 'trace slots: value, then ε coefficient', min: 0, max: 14, step: 1 },
      { key: 'h', label: 'secant distance h', min: 0.01, max: 1.2, step: 0.01, change(api) { api.set({ graph: true, secant: true, cursor: 14 }); } },
      { key: 'residual', label: 'subtract the tangent from the graph', type: 'check', change(api) { api.set({ graph: true, cursor: 14 }); } }
    ],
    predict: [
      { q: 'The inputs are (2 + 1ε) and (5 + 0ε). What is the ε coefficient of their product?', answer: 5, tol: 0.001, digits: 0,
        explain: '1 × 5 + 2 × 0 = 5; the ε² term vanishes.', reveal(api) { enter(api, 6, 8); } },
      { q: 'At (2,5), the final tangent rule is 1/2 + 5 − 0. What slope does the AD pass return?', answer: 5.5, tol: 0.001, digits: 1,
        explain: '1/2 + 5 − 0 = 5.5. The finite-difference distance does not enter this sum.', reveal(api) { enter(api, 14, 14, { graph: true }); } }
    ]
  });
})();
