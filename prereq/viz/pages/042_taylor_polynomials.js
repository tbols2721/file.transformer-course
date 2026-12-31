/* Lesson 042: exp about zero at x = 1/2, then the lesson's ln(1+x) failure at x = 2. */
(function () {
  'use strict';
  const C = Viz.colors, functions = { exp: Math.exp, sin: Math.sin, log1p: Math.log1p };
  const names = { exp: 'exp(x)', sin: 'sin x', log1p: 'ln(1 + x)' };
  function polynomial(s) {
    const n = Math.ceil(s.n), c = MathX.taylorCoeffs(s.name, n);
    if (s.n < n) c[n] *= s.n - Math.floor(s.n);
    return x => MathX.polyval(c, x);
  }
  const reset = (api, values) => api.set(Object.assign({ name: 'exp', x: 0.5, n: 0, show: true, opacity: 1 }, values));
  Viz.page({
    view: { xmin: -0.65, xmax: 1, ymin: -0.4, ymax: 3.3 },
    state: { name: 'exp', x: 0.5, n: 0, show: false, opacity: 1 },
    draw(p, s) {
      const f = functions[s.name], T = polynomial(s), n = Math.ceil(s.n);
      const prev = x => MathX.polyval(MathX.taylorCoeffs(s.name, Math.max(0, n - 1)), x);
      const lo = -0.55, hi = Math.max(0.85, s.x + 0.05), xs = MathX.linspace(lo, hi, 240);
      const vals = xs.map(f).concat([0]);
      if (s.show) vals.push(...xs.map(T), ...xs.map(prev));
      const low = Math.min(...vals), high = Math.max(...vals), span = Math.max(1, high - low);
      p.setView({ xmin: lo - 0.12, xmax: hi + 0.16, ymin: low - 0.16 * span, ymax: high + 0.26 * span });
      p.clear().axes({ ticks: false, xlabel: 'x', ylabel: 'value' });
      if (s.name === 'log1p' && hi > 1) {
        p.line(1, low, 1, high, { color: C.dim, width: 1, dash: [4, 4] });
        p.text('x = 1', 1, low, { color: C.dim, size: 12, dy: 18, align: 'center' });
      }
      if (s.show) {
        if (n > 0) p.path(xs.map(x => [x, prev(x)]), { color: C.teal, width: 1.5, dash: [5, 4], alpha: s.opacity });
        p.path(xs.map(x => [x, T(x)]), { color: C.orange, width: 3, alpha: s.opacity });
        p.line(s.x, f(s.x), s.x, T(s.x), { color: C.yellow, width: 3, alpha: s.opacity });
        p.dot(s.x, T(s.x), { color: C.orange, ring: true, r: 6, alpha: s.opacity });
      }
      p.path(xs.map(x => [x, f(x)]), { color: C.blue, width: 2.5 });
      p.dot(0, f(0), { color: C.dim, r: 4 }); p.dot(s.x, f(s.x), { color: C.blue, r: 3 });
      p.text('a = 0', 0, low, { color: C.dim, size: 12, dx: -8, dy: 38, align: 'right' });
      p.text('x = ' + Viz.fmt(s.x, 2), s.x, low, { color: C.yellow, size: 12, dy: s.name === 'log1p' && Math.abs(s.x - 1) < 0.2 ? 38 : 18, align: 'center' });
      p.text('f(x) = ' + names[s.name], lo, high + 0.18 * span, { color: C.blue, size: 13, dy: -2 });
      if (s.show) {
        p.text(Number.isInteger(s.n) ? 'Tₙ, n = ' + n : 'adding term of degree ' + n, hi, high + 0.18 * span, { color: C.orange, size: 13, align: 'right', dy: -2 });
        if (n > 0) p.text('teal dashed: T' + String(n - 1), lo, high + 0.06 * span, { color: C.teal, size: 12 });
        p.text('yellow gap: |f − polynomial|', hi, high + 0.06 * span, { color: C.yellow, size: 12, align: 'right' });
      }
    },
    readouts: [
      { label: 'centre a', value: () => 0, digits: 0 },
      { label: 'term progress (integer = degree n)', value: s => s.n, digits: 2 },
      { label: 'marked x', value: s => s.x, digits: 6 },
      { label: 'f(x)', value: s => functions[s.name](s.x), digits: 6 },
      { label: 'drawn polynomial at x', value: s => s.show ? Viz.fmt(polynomial(s)(s.x), 6) : 'not drawn yet' },
      { label: '|f(x) − drawn polynomial|', value: s => s.show ? Viz.fmt(Math.abs(functions[s.name](s.x) - polynomial(s)(s.x)), 6) : 'predict first' },
      { label: 'matched orders at a = 0', value: s => s.show ? '0 through ' + Math.floor(s.n) : 'not drawn yet' }
    ],
    steps: [
      { title: 'Can a polynomial follow this curve?', see: 'The blue curve is exp(x), and the grey dot is the fixed centre a = 0. The blue marked point is at x = 0.5: can derivatives at the centre predict its height? The view rescales to keep every curve visible; compare errors using the readouts.',
        say: 'I will build a polynomial using only derivatives at the centre.',
        enter(api) { reset(api, { show: false }); } },
      { title: 'Match the value', see: 'The orange constant T₀(x) = 1 appears through the centre. It matches exp(0), but it cannot follow the curve as x changes. The yellow vertical segment is the error at the fixed marked point.',
        say: 'The constant polynomial matches the value at the centre.',
        enter(api) { reset(api, { opacity: 0 }); api.animate({ opacity: 1 }, 900, 'inOut'); } },
      { title: 'Match the slope', see: 'The teal dashed line keeps the preceding polynomial while the orange line gains the term x. At the end T₁(x) = 1 + x matches both value and slope at the centre. The yellow error at the fixed point shrinks.',
        say: 'Adding the linear term matches the first derivative at the centre.',
        enter(api) { reset(api, {}); api.animate({ n: 1 }, 1500, 'inOut'); } },
      { title: 'Match the curvature', see: 'The orange graph bends as the term x²/2 grows; the teal dashed line is the preceding tangent approximation. At the end T₂(0.5) = 1.625000. The second derivative now matches too, and the yellow error shrinks again.',
        say: 'The quadratic term matches the second derivative without changing the value or slope at the centre.',
        enter(api) { reset(api, { n: 1 }); api.animate({ n: 2 }, 1500, 'inOut'); } },
      { title: 'Add the cubic term', see: 'The orange graph gains x³/6 while the teal dashed parabola stays fixed. At the end, T₃(0.5) and its absolute error round to 1.645833 and 0.002888. At the centre the third derivative now matches as well.',
        say: 'Each completed term matches one more derivative at the centre.',
        enter(api) { reset(api, { n: 2 }); api.animate({ n: 3 }, 1500, 'inOut'); } },
      { title: 'A function with a finite convergence radius', see: 'Switch to the lesson’s blue ln(1 + x) curve, keeping a = 0 and x = 0.5. The orange polynomial gains terms through degree 12, one at a time; the teal dashed graph is its preceding degree. This point lies inside the radius 1, where these Taylor polynomials converge to the function.',
        say: 'For the logarithm, closeness to the centre matters even when I keep adding terms.',
        enter(api) { reset(api, { name: 'log1p', n: 1 }); api.animate({ n: 12 }, 3800, 'inOut'); } },
      { title: 'Outside the radius, adding terms fails', see: 'Keep the logarithm but mark x = 2, beyond the grey boundary x = 1. At each completed degree from 1 to 12 the yellow error grows; between degrees the orange curve is still gaining its next term. The axes rescale to show the whole polynomial, so read the numerical error rather than comparing screen heights with the previous step.',
        say: 'At two, the logarithm Taylor terms do not tend to zero, so the series cannot converge.',
        enter(api) { reset(api, { name: 'log1p', x: 2, n: 1 }); api.animate({ n: 12 }, 3800, 'inOut'); } },
      { title: 'Matching is local', see: 'Return to exp at x = 0.5 and add further orange terms. At each completed degree, Tₙ⁽ᵏ⁾(0) = f⁽ᵏ⁾(0) for k ≤ n. The logarithm example shows why derivative matching alone is not a guarantee of accuracy far from the centre.',
        say: 'A Taylor polynomial matches derivatives at its centre; accuracy away from the centre needs an error argument.',
        enter(api) { reset(api, { n: 3 }); api.animate({ n: 5 }, 2200, 'inOut'); } }
    ],
    controls: [
      { key: 'n', label: 'degree n', min: 0, max: 12, step: 1, change(api) { api.set({ show: true, opacity: 1 }); } },
      { key: 'x', label: 'marked point x', min: -0.5, max: 2, step: 0.05, digits: 2 },
      { key: 'name', label: 'function (centre stays at zero)', type: 'choice', options: [['exp', 'exp(x)'], ['sin', 'sin x'], ['log1p', 'ln(1 + x), radius 1']], change(api) { api.set({ show: true, opacity: 1 }); } }
    ],
    predict: [
      { q: 'For exp about a = 0, what is T₂(0.1)? Use the constant, linear and quadratic terms.', answer: 1.105, tol: 0.0005, digits: 6,
        explain: 'T₂(x) = 1 + x + x²/2. At x = 0.1 this is 1 + 0.1 + 0.005 = 1.105.',
        reveal(api) { reset(api, { x: 0.1, n: 2 }); } },
      { q: 'For ln(1 + x) about a = 0, T₂(x) = x − x²/2. What is T₂(2)?', answer: 0, tol: 0.0005, digits: 6,
        explain: 'T₂(2) = 2 − 2²/2 = 2 − 2 = 0. Matching derivatives at zero does not force a good estimate at two.',
        reveal(api) { reset(api, { name: 'log1p', x: 2, n: 2 }); } }
    ]
  });
})();
