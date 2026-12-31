/* Exact rational operations, each rounded to a toy decimal with p significant digits. */
(function () {
  'use strict';
  const C = Viz.colors, Q = (n, d = 1n) => d < 0n ? [-n, -d] : [n, d], ten = n => 10n ** BigInt(n);
  const add = (a, b) => Q(a[0] * b[1] + b[0] * a[1], a[1] * b[1]);
  const neg = a => [-a[0], a[1]], sub = (a, b) => add(a, neg(b));
  const mul = (a, b) => Q(a[0] * b[0], a[1] * b[1]), div = (a, b) => Q(a[0] * b[1], a[1] * b[0]);
  const num = a => Number(a[0]) / Number(a[1]), one = Q(1n), two = Q(2n), zero = Q(0n);
  const integer = (x, lo, hi) => MathX.clamp(Math.round(x), lo, hi);
  function rounded(a, p) { // Round exact rational a to nearest decimal; ties go to an even last digit.
    if (a[0] === 0n) return zero;
    const sign = a[0] < 0n ? -1n : 1n; let n = a[0] * sign, d = a[1];
    let e = n.toString().length - d.toString().length;
    if (e >= 0 ? n < d * ten(e) : n * ten(-e) < d) e--;
    const k = p - 1 - e;
    if (k >= 0) n *= ten(k); else d *= ten(-k);
    let q = n / d; const r = n % d;
    if (2n * r > d || (2n * r === d && q % 2n !== 0n)) q++;
    return k >= 0 ? Q(sign * q, ten(k)) : Q(sign * q * ten(-k));
  }
  function solve(s, pivot) {
    const k = integer(s.k, 1, 8), p = integer(s.digits, 2, 6), R = a => rounded(a, p), delta = Q(1n, ten(k));
    const b1 = R(add(one, delta)), rows = pivot ? [[one, one, two], [delta, one, b1]] : [[delta, one, b1], [one, one, two]];
    const m = R(div(rows[1][0], rows[0][0])), products = rows[0].map(x => R(mul(m, x)));
    const raw = rows[1].map((x, j) => sub(x, products[j])), lower = raw.map(R); lower[0] = zero;
    const x2 = R(div(lower[2], lower[1])), x1 = R(div(R(sub(rows[0][2], R(mul(rows[0][1], x2)))), rows[0][0]));
    const exact1 = div(sub(two, b1), sub(one, delta)), exact2 = sub(two, exact1);
    const error = Math.max(Math.abs(num(sub(x1, exact1))), Math.abs(num(sub(x2, exact2))));
    const rho = Math.max(1, Math.abs(num(lower[1]))); // Coefficients only, including the original maximum 1.
    return { k, p, delta, b1, rows, m, products, raw, lower, x: [x1, x2], exact: [exact1, exact2], error, rho };
  }
  const base = { k: 4, digits: 3, pivot: false, operation: 0, exchange: 1 };
  const reset = (api, v) => api.set(Object.assign({}, base, v));
  const f = a => { const parts = num(a).toPrecision(10).split('e'); if (parts[0].includes('.')) parts[0] = parts[0].replace(/\.?0+$/, ''); return parts.join('e').replace(/-/g, '−'); };
  const pair = xs => '(' + xs.map(f).join(', ') + ')';
  Viz.page({
    view: { xmin: 0, xmax: 10, ymin: 0, ymax: 7 }, state: Object.assign({}, base),
    draw(p, s) {
      const z = solve(s, s.pivot), op = integer(s.operation, 0, 4), b = p.bounds();
      const X = t => b.xmin + t * (b.xmax - b.xmin), Y = t => b.ymin + t * (b.ymax - b.ymin);
      p.clear();
      if (op === 4) {
        const x = k => X(0.12 + 0.79 * (k - 1) / 7), y = e => Y(0.17 + 0.66 * (Math.log10(Math.max(1e-9, e)) + 9) / 9.2);
        for (const exponent of [-9, -6, -3, 0]) { p.line(x(1), y(10 ** exponent), x(8), y(10 ** exponent), { color: C.grid }); p.text(exponent === -9 ? '≤1e−9' : '1e' + String(exponent).replace('-', '−'), x(1), y(10 ** exponent), { color: C.dim, align: 'right', dx: -8, size: 12 }); }
        [false, true].forEach(pivot => {
          const points = MathX.linspace(1, 8, 8).map(k => [x(k), y(solve(Object.assign({}, s, { k }), pivot).error)]);
          p.path(points, { color: pivot ? C.orange : C.teal, width: pivot ? 2 : 4, dash: pivot ? [5, 4] : [] });
          points.forEach(a => p.dot(...a, { color: pivot ? C.orange : C.teal, r: pivot ? 3 : 5, ring: !pivot }));
        });
        [1, 4, 8].forEach(k => p.text('δ = 1e−' + k, x(k), Y(0.1), { color: C.dim, align: 'center', size: 12 }));
        p.line(x(z.k), Y(0.17), x(z.k), Y(0.85), { color: C.yellow, dash: [3, 5], width: 1 });
        p.text('max coordinate error · teal: no swap · orange: swap', X(0.5), Y(0.93), { align: 'center', size: 14 });
        return;
      }
      const lower = op >= 2 ? z.lower : z.rows[1];
      p.text(s.pivot ? 'After exchanging the equations' : 'Original equation order', X(0.5), Y(0.92), { color: s.pivot ? C.orange : C.teal, align: 'center', size: 17 });
      p.rect(X(0.1), Y(0.49), X(0.9) - X(0.1), Y(0.82) - Y(0.49), { color: C.blue, fill: C.blue, fillAlpha: 0.05 });
      if (op >= 2) p.rect(X(0.39), Y(0.51), X(0.59) - X(0.39), Y(0.64) - Y(0.51), { color: C.yellow, fill: C.yellow, fillAlpha: 0.15 });
      p.line(X(0.65), Y(0.51), X(0.65), Y(0.8), { color: C.dim, width: 1 });
      const row = (r, y, offset) => r.forEach((v, j) => p.text(f(v), X([0.25, 0.5, 0.77][j] + offset), Y(y), { align: 'center', mono: true, size: 16 }));
      const exchange = MathX.clamp(s.exchange, 0, 1), offset = 0.07 * Math.sin(Math.PI * exchange);
      row(z.rows[0], 0.57 + 0.16 * exchange, -offset); row(lower, 0.73 - 0.16 * exchange, offset);
      if (op >= 1) p.text('m = ' + f(z.m) + '   ·   R₂ ← R₂ − m R₁', X(0.5), Y(0.42), { color: C.yellow, align: 'center' });
      if (op === 1) p.text('m R₁ = ' + z.products.map(f).join(', '), X(0.5), Y(0.32), { color: C.dim, align: 'center', mono: true });
      if (op === 2) {
        p.text('U₂₂:  ' + f(z.rows[1][1]) + ' − ' + f(z.products[1]) + ' = ' + f(z.raw[1]) + ' → ' + f(z.lower[1]), X(0.5), Y(0.32), { align: 'center', color: C.yellow });
        p.text('rhs:  ' + f(z.rows[1][2]) + ' − ' + f(z.products[2]) + ' = ' + f(z.raw[2]) + ' → ' + f(z.lower[2]), X(0.5), Y(0.24), { align: 'center', color: C.dim });
      }
      if (op === 3) {
        p.text('x₂ = c₂ / U₂₂;  x₁ = (c₁ − U₁₂ x₂) / U₁₁', X(0.5), Y(0.32), { align: 'center', color: C.dim, size: 14 });
        p.text('computed x = ' + pair(z.x), X(0.5), Y(0.23), { align: 'center', color: C.yellow, size: 18 });
      }
      if (op >= 2) { const w = 0.78 * Math.log10(z.rho) / 8; p.line(X(0.11), Y(0.1), X(0.89), Y(0.1), { color: C.grid, width: 8 }); p.line(X(0.11), Y(0.1), X(0.11 + w), Y(0.1), { color: C.yellow, width: 8 }); p.text('log₁₀ ρ = ' + Viz.fmt(Math.log10(z.rho), 3) + '   (bar range 0 to 8)', X(0.5), Y(0.055), { align: 'center', size: 12, color: C.dim }); }
    },
    readouts: [
      { label: 'δ; significant digits', value: s => '1e−' + integer(s.k, 1, 8) + '; ' + integer(s.digits, 2, 6) },
      { label: 'intended exact x', value: () => '(1, 1)' },
      { label: 'exact stored-system x (rounded display)', value: s => pair(solve(s, false).exact) },
      { label: 'computed x: no swap / swap', value: s => pair(solve(s, false).x) + ' / ' + pair(solve(s, true).x) },
      { label: 'error against stored system: no swap / swap', value: s => [false, true].map(v => solve(s, v).error.toExponential(3)).join(' / ') },
      { label: 'rounded coefficient growth ρ: no swap / swap', value: s => [false, true].map(v => solve(s, v).rho.toPrecision(6)).join(' / ') }
    ],
    steps: [
      { title: 'Can the order change the computed answer?', see: 'The blue box holds the augmented matrix of δ x₁ + x₂ = 1 + δ and x₁ + x₂ = 2; its last column is the right-hand side. The intended exact solution is (1, 1). Can exchanging the equations change a rounded computation? The toy arithmetic rounds every input and operation to the chosen significant digits, with ties to an even last digit.',
        say: 'The equations have one exact solution, but the order of rounded operations can matter.', enter(api) { reset(api, { k: 3, digits: 6 }); } },
      { title: 'A small pivot creates a large multiplier', see: 'Now use δ = 0.0001 and 3 significant digits; the stored first right-hand side is 1. The teal heading marks no row exchange, and the yellow multiplier is m = 10000. The grey row is the rounded product m R₁, ready to subtract.',
        say: 'Dividing by the small pivot makes a large multiplier.', enter(api) { reset(api); api.animate({ operation: 1 }, 900); } },
      { title: 'Watch the small digits disappear', see: 'Subtract the scaled first row from the second; the blue box becomes triangular. The yellow cell is U₂₂: the exact subtraction gives −9999, which rounds to −10000; the right-hand side −9998 rounds to the same value. The yellow bar measures coefficient growth ρ = 10000, excluding the right-hand side and multiplier.',
        say: 'Rounding erases the difference between the two large negative numbers.', enter(api) { reset(api, { operation: 1 }); api.animate({ operation: 2 }, 1100); } },
      { title: 'Back-substitution gives the wrong first coordinate', see: 'The lower equation gives x₂ = 1, then the upper equation gives x₁ = 0. The computed pair (0, 1) differs from the intended pair (1, 1). The read-outs also compare against the exact solution of the stored system, so input rounding is kept separate from elimination error.',
        say: 'A well-conditioned system can still be solved badly by an unstable order of operations.', enter(api) { reset(api, { operation: 2 }); api.animate({ operation: 3 }, 1000); } },
      { title: 'Exchange whole equations', see: 'The orange heading marks the other order: the row with first coefficient 1 moves to the top, with its right-hand side 2. The multiplier becomes 0.0001. The variables keep their order; only the equations move.',
        say: 'A row exchange moves the whole equation and does not exchange the unknowns.', enter(api) { reset(api, { pivot: true, exchange: 0 }); api.animate({ exchange: 1 }, 1400).then(() => api.animate({ operation: 1 }, 800)); } },
      { title: 'Eliminate, then substitute in the new order', see: 'With the orange row order, the updated coefficient and right-hand side both round to 1, and back-substitution gives (1, 1). The coefficient growth is ρ = 1. Small terms still disappear, but no large intermediate coefficient is created in this example.',
        say: 'Pivoting repairs this example, though bounded multipliers alone do not guarantee small growth for every matrix.', enter(api) { reset(api, { pivot: true, operation: 1 }); api.animate({ operation: 2 }, 1000).then(() => api.animate({ operation: 3 }, 1200)); } },
      { title: 'Compare errors as the pivot shrinks', see: 'Teal rings show no exchange; orange dots and a dashed line show the exchanged order, at the same precision. The horizontal positions are powers of ten in δ, decreasing rightward; vertical positions are logarithms of the maximum coordinate error against the exact stored system. Errors at or below 1e−9 share the floor, including exact zeros; connecting lines only guide the eye between sampled powers. Move the precision slider: growth can amplify rounding, while it does not itself measure the sensitivity of Aδ.',
        say: 'The multiplier and growth describe the computation; the condition number describes the problem.', enter(api) { reset(api, { operation: 4 }); } }
    ],
    controls: [
      { key: 'digits', label: 'significant decimal digits', min: 2, max: 6, step: 1 },
      { key: 'k', label: 'pivot δ = 10 to the power −k', min: 1, max: 8, step: 1 },
      { key: 'pivot', label: 'exchange the rows first', type: 'check', change(api) { api.set({ exchange: 1 }); } },
      { key: 'operation', label: '0 input · 1 multiply · 2 subtract · 3 solve · 4 errors', min: 0, max: 4, step: 1 }
    ],
    predict: [
      { q: 'At δ = 0.001 in exact arithmetic, what is the multiplier without a row exchange?', answer: 1000, tol: 0.005, digits: 0, explain: 'm = 1/δ = 1/0.001 = 1000.', reveal(api) { reset(api, { k: 3, digits: 6, operation: 1 }); } },
      { q: 'At δ = 0.0001 with 3 significant digits and no row exchange, U₂₂ and c₂ both round to −10000. What computed x₁ follows?', answer: 0, tol: 0.005, digits: 0, explain: 'x₂ = (−10000)/(−10000) = 1. Then x₁ = (1 − 1)/0.0001 = 0.', reveal(api) { reset(api, { operation: 3 }); } }
    ]
  });
})();
