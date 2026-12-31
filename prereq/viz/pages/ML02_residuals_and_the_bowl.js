/* ML02: the five-point example. Panels use fractions of the actual stage bounds. */
(function () {
  'use strict';
  const C = Viz.colors, x = [0, 1, 2, 3, 4], y = [1, 3, 2, 5, 4];
  const residuals = s => y.map((v, i) => v - s.a - s.b * x[i]);
  const loss = (a, b) => y.reduce((v, yi, i) => v + (yi - a - b * x[i]) ** 2, 0);
  const total = MathX.variance(y) * y.length;
  const base = { a: 1, b: 0, phase: 0, squares: false, units: 'x', extend: false };
  const start = (api, values, target) => { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 2200, 'inOut'); };
  const levels = [4, 6, 10, 18, 30, 50].map(v => MathX.contourSegments(loss, v, 0, 3, 0, 1.2, 65));
  function panel(p, left, right, lo, hi, bottom, top, title, axis) {
    const B = p.bounds(), X = u => B.xmin + u * (B.xmax - B.xmin), Y = v => B.ymin + v * (B.ymax - B.ymin);
    const px = v => X(left + (right - left) * (v - lo) / (hi - lo));
    const py = v => Y(.15 + .67 * (v - bottom) / (top - bottom));
    p.line(px(lo), py(bottom), px(hi), py(bottom), { color: C.dim, width: 1 });
    p.line(px(lo), py(bottom), px(lo), py(top), { color: C.dim, width: 1 });
    p.text(title, X((left + right) / 2), Y(.91), { align: 'center', size: 13 });
    p.text(axis, X((left + right) / 2), Y(.06), { align: 'center', size: 12, color: C.dim });
    [bottom, top].forEach(v => p.text(String(v).replace('-', '−'), px(lo), py(v), { align: 'right', dx: -6, size: 11, color: C.dim }));
    return { x: px, y: py };
  }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: base,
    draw(p, s) {
      p.clear();
      const end = s.extend ? 6 : 4, f = v => s.a + s.b * v;
      const A = panel(p, .07, .48, 0, end, -1, 8, 'Data: y and a + bx', s.units === 'scaled' ? 'u: 0 to ' + end * 1000 : s.units === 'shifted' ? 'v: 10 to ' + (end + 10) : 'x: 0 to ' + end);
      if (s.extend) p.rect(A.x(4), A.y(-1), A.x(6) - A.x(4), A.y(8) - A.y(-1), { fill: C.grid, fillAlpha: .8, width: 0 });
      if (s.phase >= 1) {
        residuals(s).forEach((r, i) => {
          const xx = A.x(x[i]), yy = A.y(f(x[i])), dy = A.y(y[i]) - yy;
          // Make genuine screen squares even though the two panel axes have different scales.
          const B = p.bounds(), w = Math.abs(dy) * p.h / p.w * (B.xmax - B.xmin) / (B.ymax - B.ymin);
          const sign = xx + w <= A.x(end) ? 1 : -1;
          if (s.squares) p.rect(xx, Math.min(yy, A.y(y[i])), sign * w, Math.abs(dy), { color: C.orange, fill: C.orange, fillAlpha: .10, width: 1 });
          p.line(xx, yy, xx, A.y(y[i]), { color: C.orange, width: 2 });
        });
        p.line(A.x(0), A.y(f(0)), A.x(end), A.y(f(end)), { color: C.blue, width: 3 });
      }
      x.forEach((v, i) => p.dot(A.x(v), A.y(y[i]), { color: C.teal, r: 5 }));
      if (s.phase === 5) p.line(A.x(0), A.y(3), A.x(end), A.y(3), { color: C.dim, dash: [4, 4] });
      if (s.phase >= 2) {
        const Q = panel(p, .61, .95, 0, 3, 0, 1.2, 'SSE contours; vertical axis b', 'intercept a: 0 to 3');
        levels.forEach(segs => p.segments(segs.map(g => g.map(v => [Q.x(v[0]), Q.y(v[1])])), { color: C.blue, width: 1, alpha: .65 }));
        p.dot(Q.x(1.4), Q.y(.8), { color: C.yellow, r: 6, ring: true });
        p.dot(Q.x(s.a), Q.y(s.b), { color: C.yellow, r: 4 });
      }
      if (s.extend) p.dot(A.x(6), A.y(f(6)), { color: C.yellow, r: 6, ring: true });
    },
    readouts: [
      { label: 'a in the chosen coordinate', value: s => s.units === 'shifted' ? s.a - 10 * s.b : s.a, digits: 4 },
      { label: 'b in the chosen coordinate', value: s => s.units === 'scaled' ? s.b / 1000 : s.b, digits: 4 },
      { label: 'SSE = Σrᵢ²', value: s => loss(s.a, s.b), digits: 4 },
      { label: 'Σrᵢ = −½ ∂L/∂a', value: s => residuals(s).reduce((a, b) => a + b, 0), digits: 4 },
      { label: 'Σxᵢrᵢ = −½ ∂L/∂b (original x)', value: s => residuals(s).reduce((v, r, i) => v + x[i] * r, 0), digits: 4 },
      { label: 'TSS = Σ(yᵢ − ȳ)²', value: () => total, digits: 4 },
      { label: 'R² = 1 − SSE/TSS', value: s => 1 - loss(s.a, s.b) / total, digits: 4 },
      { label: 'prediction at original x = 6', value: s => s.a + 6 * s.b, digits: 4 }
    ],
    steps: [
      { title: 'Which line should fit these points?', see: 'The teal dots are the five observations from the lesson. Which blue line would make the squared vertical gaps as small as possible?', say: 'the observations stay fixed while I choose an intercept and a slope.', enter(api) { start(api, {}); } },
      { title: 'Give each residual an area', see: 'The blue line starts at a = 1, b = 0. Orange segments are residuals y minus the prediction; each orange square has that segment as its side. The squares use the vertical target scale in both directions, so their areas compare squared errors, not input distances.', say: 'the loss is the sum of the squared residuals.', enter(api) { start(api, { phase: 1, squares: true }); } },
      { title: 'A dot now stands for a whole line', see: 'The blue contours on the right join coefficient pairs with equal SSE. The solid yellow dot is the current pair; the yellow ring marks the fitted pair. Moving either slider changes the line and moves the solid dot through the bowl.', say: 'each point in coefficient space names one candidate line.', enter(api) { start(api, { phase: 2, squares: true }); } },
      { title: 'Move to the bottom', see: 'The yellow dot moves to (7/5, 4/5), and the blue line follows. At the end both residual sums are zero and SSE is 3.6000. These are the normal equations Aᵀr = 0.', say: 'at the least squares fit, the residual is orthogonal to both columns of the design.', enter(api) { start(api, { phase: 3, squares: true }, { a: 1.4, b: .8 }); } },
      { title: 'Try to beat the bottom', see: 'The pair moves by d = (1/5, −1/10) from the fit. SSE rises to 3.7000 because L(θ̂ + d) = L(θ̂) + ‖Ad‖². The added square is nonnegative for every d, which proves the minimum.', say: 'a perturbation adds a squared length to the minimum loss.', enter(api) { start(api, { phase: 4, squares: true, a: 1.4, b: .8 }, { a: 1.6, b: .7 }); } },
      { title: 'Compare with the best constant', see: 'The grey dashed mean line has TSS = 10.0000. The blue line moves from that constant to the fit, where SSE = 3.6000 and R² = 0.6400. This ratio describes these training rows.', say: 'R squared is one minus S S E divided by T S S.', enter(api) { start(api, { phase: 5, squares: true, a: 3, b: 0 }, { a: 1.4, b: .8 }); } },
      { title: 'Change the coordinate, keep the predictions', see: 'The input is now u = 1000x, and the slope readout becomes 0.0008. The line, residuals and SSE stay fixed; the bowl still uses the original a and b. Choose v = x + 10 to move the origin instead.', say: 'coefficient sizes depend on the units and the origin.', enter(api) { start(api, { phase: 6, squares: true, a: 1.4, b: .8, units: 'scaled' }); } },
      { title: 'The bowl proves a fit, not a forecast', see: 'The shaded strip extends beyond the observed inputs; the yellow ring there is the prediction at x = 6. No new targets have appeared to check it. Aᵀr = 0 and R² = 0.6400 remain facts about the fitted rows, not evidence for extrapolation.', say: 'least squares minimizes training loss; extrapolation needs evidence beyond the fitted rows.', enter(api) { start(api, { phase: 7, a: 1.4, b: .8, extend: true }); } }
    ],
    controls: [
      { key: 'a', label: 'intercept a in original x', min: 0, max: 3, step: .02, change(api) { api.set({ phase: 3, extend: false }); } },
      { key: 'b', label: 'slope b in original x', min: 0, max: 1.2, step: .01, change(api) { api.set({ phase: 3, extend: false }); } },
      { key: 'squares', label: 'draw residual squares', type: 'check' },
      { key: 'units', label: 'input coordinate (same function)', type: 'choice', options: [['x', 'x'], ['scaled', 'u = 1000x'], ['shifted', 'v = x + 10']] }
    ],
    predict: [
      { q: 'For these five targets, TSS = 10 and the fitted SSE = 18/5. What is R²?', answer: .64, tol: .0005, digits: 4, explain: 'R² = 1 − (18/5)/10 = 1 − 0.36 = 0.64.', reveal(api) { api.goto(5); } },
      { q: 'At (a,b) = (1,0), the residuals are 0,2,1,4,3. What is ∂L/∂a?', answer: -20, tol: .005, digits: 0, explain: '∂L/∂a = −2Σrᵢ = −2 × (0+2+1+4+3) = −20.', reveal(api) { api.goto(1); } }
    ]
  });
})();
