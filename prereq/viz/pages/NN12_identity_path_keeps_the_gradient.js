/* NN12: identical scalar branch Jacobians, products, and signed path contributions. */
(function () {
  'use strict';
  const C = Viz.colors, integer = (x, lo, hi) => MathX.clamp(Math.round(x), lo, hi);
  const base = { L: 1, a: 0.5, residual: false, paths: false, bounds: false, reveal: 1 };
  function enter(api, patch, target, ms) { api.set(Object.assign({}, base, patch)); if (target) api.animate(target, ms, 'inOut'); }
  const choose = (n, k) => Math.round(MathX.binomialPmf(n, k, 0.5) * 2 ** n);
  const length = s => integer(s.L, 1, 50);
  const science = x => x === 0 ? '0' : x.toExponential(6).replace(/-/g, '−');
  const power = n => String(n).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'['0123456789'.indexOf(c)] || '⁻').join('');
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: base,
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, X = u => b.xmin + u * w, Y = v => b.ymin + v * h;
      const L = integer(s.L, 1, 50), visible = integer(s.reveal, 1, L);
      p.clear();
      if (s.paths && L <= 4) {
        const paths = Array.from({ length: 2 ** L }, (_, mask) => ({ mask, k: Array.from({ length: L }, (_, j) => (mask >> j) & 1).reduce((a, c) => a + c, 0) })).sort((a, b) => a.k - b.k);
        const row = 0.66 / paths.length, stride = 0.47 / L;
        paths.forEach((path, i) => {
          const y = 0.83 - i * row;
          for (let j = 0; j < L; j++) {
            const x = 0.1 + j * stride, take = (path.mask >> j) & 1;
            if (take) p.path([[X(x), Y(y)], [X(x + stride * 0.5), Y(y + row * 0.34)], [X(x + stride), Y(y)]], { color: C.orange, dash: [3, 3], width: L === 4 ? 1 : 1.5 });
            else p.line(X(x), Y(y), X(x + stride), Y(y), { color: path.k === 0 ? C.yellow : C.dim, width: path.k === 0 ? 3 : 1 });
          }
        });
        for (let k = 0; k <= L; k++) {
          const first = paths.findIndex(path => path.k === k), count = choose(L, k), y = 0.83 - (first + (count - 1) / 2) * row;
          const term = count * s.a ** k;
          p.text('k=' + k + ': ' + count + ' × a' + power(k) + ' = ' + Viz.fmt(term, 3).replace('-', '−'), X(0.64), Y(y), { color: k === 0 ? C.yellow : C.orange, size: 12 });
        }
        p.text('Flat: skip · dashed bump: branch', X(0.5), Y(0.94), { align: 'center', color: C.dim });
        p.text('Σ C(L,k)aᵏ = (1+a)ᴸ = ' + Viz.fmt((1 + s.a) ** L, 3).replace('-', '−'), X(0.5), Y(0.09), { align: 'center', color: C.yellow });
        return;
      }
      // Log magnitudes: zeros go on a separate rail, never through log(0).
      const series = [Array.from({ length: L + 1 }, (_, k) => s.a ** k)];
      if (s.residual) series.push(Array.from({ length: L + 1 }, (_, k) => (1 + s.a) ** k));
      const logs = series.flat().filter(v => v !== 0).map(v => Math.log10(Math.abs(v)));
      if (s.bounds) { const r = Math.abs(s.a); logs.push(L * Math.log10(1 + r)); if (r < 1) logs.push(L * Math.log10(1 - r)); }
      const lo = Math.floor(Math.min(0, ...logs)) - 1, hi = Math.ceil(Math.max(0, ...logs)) + 1;
      const x = k => X(0.15 + 0.74 * k / L), y = v => v === 0 ? Y(0.12) : Y(0.24 + 0.54 * (Math.log10(Math.abs(v)) - lo) / (hi - lo));
      [lo, 0, hi].forEach(e => {
        const yy = Y(0.24 + 0.54 * (e - lo) / (hi - lo)); p.line(X(0.13), yy, X(0.93), yy, { color: C.grid, width: 1 });
        if (e === 0 || Math.abs(e) / (hi - lo) > 0.12) p.text('10' + power(e), X(0.1), yy, { color: C.dim, align: 'right', size: 12 });
      });
      if (series.some(xs => xs.includes(0))) { p.line(X(0.13), Y(0.12), X(0.93), Y(0.12), { color: C.dim, dash: [2, 4], width: 1 }); p.text('zero', X(0.1), Y(0.12), { align: 'right', color: C.dim, size: 12 }); }
      series.forEach((xs, j) => {
        const color = j === 0 ? C.teal : C.orange, dx = (j === 0 ? -0.008 : 0.008) * w;
        for (let k = 0; k <= visible; k++) {
          const at = x(k) + dx;
          p.line(at, y(1), at, y(xs[k]), { color, width: L > 20 ? 1 : 2, alpha: 0.55 });
          p.dot(at, y(xs[k]), { color, r: L > 20 ? 2 : 4 });
        }
        p.path(xs.slice(0, visible + 1).map((v, k) => [x(k) + dx, y(v)]), { color, width: L > 20 ? 1 : 2 });
      });
      if (s.bounds) {
        const r = Math.abs(s.a), lower = Math.max(0, 1 - r) ** L, upper = (1 + r) ** L;
        p.line(X(0.95), y(lower), X(0.95), y(upper), { color: C.yellow, width: 3 });
        p.dot(X(0.95), y(lower), { color: C.yellow, r: 4 }); p.dot(X(0.95), y(upper), { color: C.yellow, r: 4 });
      }
      p.text('Plain: ×a', X(0.12), Y(0.94), { color: C.teal });
      if (s.residual) p.text('Residual: ×(1+a)', X(0.91), Y(0.94), { color: C.orange, align: 'right' });
      p.text(s.paths ? 'All paths fit for L ≤ 4; here: depth products' : 'Log magnitude · signs in read-outs', X(0.5), Y(0.86), { color: C.dim, align: 'center', size: 13 });
      p.text('Blocks traversed: 0 → ' + L, X(0.5), Y(0.045), { color: C.dim, align: 'center' });
    },
    readouts: [
      { label: 'L / a / 1+a', value: s => (length(s) + ' / ' + Viz.fmt(s.a, 2) + ' / ' + Viz.fmt(1 + s.a, 2)).replace(/-/g, '−') },
      { label: 'plain signed gradient aᴸ (upstream = 1)', value: s => science(s.a ** length(s)) },
      { label: 'residual signed gradient (1+a)ᴸ', value: s => science((1 + s.a) ** length(s)) },
      { label: 'number of symbolic paths 2ᴸ', value: s => String(2 ** length(s)) },
      { label: 'all-skip contribution', value: () => 1, digits: 0 },
      { label: 'counts by k (L ≤ 4)', value: s => length(s) <= 4 ? Array.from({ length: length(s) + 1 }, (_, k) => choose(length(s), k)).join(', ') : 'C(L,k); full path drawing for L ≤ 4' },
      { label: 'magnitude bound: max(0,1−|a|)ᴸ … (1+|a|)ᴸ', value: s => science(Math.max(0, 1 - Math.abs(s.a)) ** length(s)) + ' … ' + science((1 + Math.abs(s.a)) ** length(s)) }
    ],
    steps: [
      { title: 'What does one layer multiply?', see: 'The teal marks track a unit upstream gradient through one plain scalar layer with branch derivative a = 0.5. The vertical axis shows magnitude on a logarithmic scale; the bar starts at magnitude 1. What changes when a copy of the input also reaches the output?', say: 'a plain layer multiplies the gradient by the branch derivative.', enter(api) { enter(api, {}); } },
      { title: 'Add the identity route', see: 'The orange residual block multiplies by 1 + a = 1.5. The derivative of a sum adds the copy derivative 1 and the branch derivative 0.5. The teal plain layer still multiplies by 0.5.', say: 'the residual derivative is one plus the branch derivative.', enter(api) { enter(api, { residual: true }); } },
      { title: 'Compose three blocks', see: 'Each new pair of marks adds another factor: teal a, orange 1 + a. At L = 3 and a = 0.5, the plain derivative is 0.125 and the residual derivative is 3.375. Equal vertical gaps represent equal multiplicative changes, and the signed values are below the picture.', say: 'the chain rule multiplies the derivatives along depth.', enter(api) { enter(api, { L: 3, residual: true }, { reveal: 3 }, 2200); } },
      { title: 'Expand the product into paths', see: 'Each line is one symbolic path through the same three blocks: a flat segment skips, and a dashed orange bump takes a branch. Grouped by branch count k, the counts are 1, 3, 3, 1; multiply each count by aᵏ to get its signed contribution. The yellow all-skip path contributes exactly 1. This is an expansion of fixed local derivatives, not separately executed nonlinear networks.', say: 'add the path contributions; do not average them.', enter(api) { enter(api, { L: 3, residual: true, paths: true, reveal: 3 }); } },
      { title: 'A weak positive branch', see: 'With a = 0.01, the teal product collapses while the orange product stays near magnitude 1 over this depth. At L = 50 the plain product is 10⁻¹⁰⁰, while the residual product is 1.644632 to six decimal places. A fixed positive branch still accumulates growth as depth increases.', say: 'a weak branch gives a factor near one, but depth still matters.', enter(api) { enter(api, { L: 50, a: 0.01, residual: true }, { reveal: 50 }, 3600); } },
      { title: 'A negative branch can erase the benefit', see: 'Now a = −0.5, so the residual factor is 0.5. Both magnitudes decay geometrically; teal and orange have the same height at each depth, drawn slightly apart so both remain visible. Their signed derivatives can differ at odd depths.', say: 'the branch can oppose the identity and make the total shrink.', enter(api) { enter(api, { L: 50, a: -0.5, residual: true }, { reveal: 50 }, 3600); } },
      { title: 'The identity term can cancel completely', see: 'Set a = −1 in the three-block path picture. The groups contribute 1, −3, 3, −1 and sum to 0. The yellow identity path is still present, but the complete derivative vanishes.', say: 'an identity contribution does not promise a nonzero total gradient.', enter(api) { enter(api, { L: 3, a: -1, residual: true, paths: true, reveal: 3 }); } },
      { title: 'What is actually guaranteed?', see: 'For the identical scalar branches, the yellow bracket bounds the residual magnitude by max(0, 1 − |a|)ᴸ and (1 + |a|)ᴸ. With |a| = 0.1 and L = 50, these bounds already span decay and growth. The identity contributes 1 to the path sum; it gives no depth-independent lower bound on the total.', say: 'the identity path survives in the sum, while the size of the sum depends on every branch.', enter(api) { enter(api, { L: 50, a: 0.1, residual: true, bounds: true, reveal: 50 }); } }
    ],
    controls: [
      { key: 'L', label: 'number of scalar blocks L', min: 1, max: 50, step: 1, change(api) { api.set({ reveal: 50, residual: true }); } },
      { key: 'a', label: 'branch derivative a', min: -1, max: 1.5, step: 0.01, change(api) { api.set({ residual: true }); } },
      { key: 'paths', label: 'show every path for L ≤ 4', type: 'check', change(api) { api.set({ residual: true }); } },
      { key: 'bounds', label: 'show residual bounds on the depth plot', type: 'check', change(api) { api.set({ residual: true }); } }
    ],
    predict: [
      { q: 'With a = 0.5 and L = 3, what derivative does the residual stack give a unit upstream gradient?', answer: 3.375, tol: 0.0005, digits: 3, explain: '(1 + 0.5)³ = 1.5 × 1.5 × 1.5 = 3.375. The all-skip contribution is only one term of that sum.', reveal(api) { enter(api, { L: 3, residual: true, paths: true, reveal: 3 }); } },
      { q: 'At L = 3 and a = −1, what is the sum of all signed path contributions?', answer: 0, tol: 0.0005, digits: 0, explain: 'By branch count: 1 − 3 + 3 − 1 = 0. Equivalently, (1 − 1)³ = 0.', reveal(api) { enter(api, { L: 3, a: -1, residual: true, paths: true, reveal: 3 }); } }
    ]
  });
})();
