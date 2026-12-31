/* Lesson 069: perturbations, SVD truncation, and the minimum compatible rank. */
(function () {
  'use strict';
  const C = Viz.colors, M = MathX.mat2, samples = MathX.linspace(0, 2 * Math.PI, 181);
  const matrices = { worked: [[3, 0], [4, 5]], aligned: [[5, 0], [0, 2]], distance: [[3, 0], [0, 1]] };
  const base = { example: 'worked', amount: 0, left: 0, right: 90, budget: 0, rulers: false, axes: false, uncertainty: false, candidate: false };
  const reset = (api, values) => api.set(Object.assign({}, base, values));
  function data(s) {
    const A = matrices[s.example], l = s.left * Math.PI / 180, r = s.right * Math.PI / 180;
    // Snap trigonometric zeros at quadrant boundaries, so the diagonal truncation is exact.
    const clean = x => Math.abs(x) < 1e-14 ? 0 : x;
    const u = [clean(Math.cos(l)), clean(Math.sin(l))], v = [clean(Math.cos(r)), clean(Math.sin(r))];
    const E = u.map(x => v.map(y => s.amount * x * y)), B = A.map((row, i) => row.map((x, j) => x + E[i][j]));
    return { A, E, B, a: M.svd(A), b: M.svd(B), norm: M.svd(E).s[0] };
  }
  const rank = s => data(s).a.s.filter(x => x > s.budget).length;
  Viz.page({
    view: { xmin: -10, xmax: 10, ymin: -7, ymax: 7, equal: true }, state: Object.assign({}, base),
    draw(p, s) {
      const d = data(s), b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin;
      const X = t => b.xmin + W * t, Y = t => b.ymin + H * t;
      const cx = X(0.5), cy = Y(s.rulers ? 0.61 : 0.5);
      const extent = [0, 1].map(i => Math.max(1, Math.hypot(...d.A[i]), s.uncertainty ? 0 : Math.hypot(...d.B[i])));
      const k = Math.min(W * 0.39 / extent[0], H * (s.rulers ? 0.27 : 0.36) / extent[1]);
      const at = a => [cx + k * a[0], cy + k * a[1]], curve = A => samples.map(t => at(M.apply(A, [Math.cos(t), Math.sin(t)])));
      p.clear();
      p.line(...at([-extent[0], 0]), ...at([extent[0], 0]), { color: C.grid, width: 1 });
      p.line(...at([0, -extent[1]]), ...at([0, extent[1]]), { color: C.grid, width: 1 });
      p.circle(cx, cy, k, { color: C.dim, dash: [3, 5], width: 1 });
      p.path(curve(d.A), { color: C.blue, width: 3, close: true, fill: C.blue, fillAlpha: 0.06 });
      if (!s.uncertainty && s.amount > 0) p.path(curve(d.B), { color: C.orange, width: 2.5 });
      if (s.uncertainty && s.candidate) {
        if (s.budget < 3) p.line(...at([-3, 0]), ...at([3, 0]), { color: C.orange, width: 4 });
        else p.dot(cx, cy, { color: C.orange, r: 5 });
      }
      if (s.axes) [0, 1].forEach(i => {
        const svd = s.uncertainty ? d.a : d.b, tip = at([svd.U[0][i] * svd.s[i], svd.U[1][i] * svd.s[i]]);
        p.arrow(cx, cy, ...tip, { color: C.yellow, width: 2 });
        if (svd.s[i] > 0.02) p.text('σ' + (i === 0 ? '₁' : '₂'), ...tip, { color: C.yellow, dx: i ? -14 : 12, dy: i ? 15 : -12 });
      });
      const name = s.uncertainty ? 'observed B' : 'A';
      p.text(name + ' = [' + d.A.map(row => row.join(', ')).join('; ') + ']', X(0.5), Y(0.95), { color: C.blue, align: 'center', size: 16 });
      if (s.rulers) {
        const radius = s.uncertainty ? s.budget : d.norm, end = Math.max(...d.a.s) + radius + 0.4;
        const x = value => X(0.12 + 0.76 * value / end);
        [0, 1].forEach(i => {
          const y = Y(i === 0 ? 0.2 : 0.09), a = d.a.s[i], actual = s.uncertainty ? (s.candidate ? (a > s.budget ? a : 0) : a) : d.b.s[i];
          p.line(x(0), y, x(end), y, { color: C.dim, width: 1 });
          p.line(x(Math.max(0, a - radius)), y, x(a + radius), y, { color: C.yellow, width: 9, alpha: 0.45 });
          p.dot(x(a), y, { color: C.blue, r: 6, ring: true });
          if (!s.uncertainty || s.candidate) p.dot(x(actual), y, { color: C.orange, r: 3 });
          p.text('σ' + (i === 0 ? '₁' : '₂'), X(0.055), y, { color: C.dim, align: 'center' });
          p.line(x(0), y - H * 0.012, x(0), y + H * 0.012, { color: C.dim });
        });
        p.text('0', x(0), Y(0.035), { color: C.dim, align: 'center', size: 12 });
        p.text(Viz.fmt(end, 3), x(end), Y(0.035), { color: C.dim, align: 'center', size: 12 });
      }
    },
    readouts: [
      { label: 'blue singular values', value: s => data(s).a.s.map(x => Viz.fmt(x, 6)).join(', ') },
      { label: 'orange singular values', value: s => s.uncertainty ? (s.candidate ? (s.budget < 3 ? '3.000000, 0.000000' : '0.000000, 0.000000') + ' (candidate)' : 'true matrix unknown') : data(s).b.s.map(x => Viz.fmt(x, 6)).join(', ') },
      { label: '‖E‖₂ (known perturbation)', value: s => s.uncertainty ? 'unknown; bounded by δ' : Viz.fmt(data(s).norm, 6) },
      { label: 'absolute shifts', value: s => s.uncertainty ? 'each at most δ' : data(s).b.s.map((x, i) => Viz.fmt(Math.abs(x - data(s).a.s[i]), 6)).join(', ') },
      { label: 'δ; r_δ = #{σᵢ(B) > δ}', value: s => s.uncertainty ? Viz.fmt(s.budget, 6) + '; ' + rank(s) : 'use the budget steps' },
      { label: 'distance of blue matrix to rank at most 1', value: s => data(s).a.s[1], digits: 6 }
    ],
    steps: [
      { title: 'How far can a stretch factor move?', see: 'The blue ellipse is the image of the grey unit circle under A = [[3, 0], [4, 5]]. The circle and ellipse use the same length scale, and the picture fits itself to the frame. If the matrix changes a little, how far can each singular value move?',
        say: 'A singular value measures a stretch of the unit circle.', enter(api) { reset(api); } },
      { title: 'Change one entry by a known amount', see: 'Add E = [[0, 0.1], [0, 0]]: the orange ellipse is the image under A + E, and yellow arrows mark its semi-axes. The blue singular values 6.708204 and 2.236068 become 6.730899 and 2.169101, rounded to six places. On the rulers, blue rings are the old values, orange dots are the new values, and yellow bands extend by ‖E‖₂ = 0.1 on either side, clipped at zero.',
        say: 'Each sorted singular value moves by at most the operator norm of the perturbation.', enter(api) { reset(api, { axes: true, rulers: true }); api.animate({ amount: 0.1 }, 2000); } },
      { title: 'Turn the perturbation without changing its size', see: 'The left direction of E turns while its operator norm stays 0.1; the original blue matrix stays fixed. Each orange dot stays inside its yellow band. The controls set E = ε u vᵀ, where u and v are unit vectors at the two chosen angles; this family has ‖E‖₂ = ε.',
        say: 'The bound controls the amount of movement, not its sign or its direction.', enter(api) { reset(api, { amount: 0.1, axes: true, rulers: true }); api.animate({ left: 90 }, 2200); } },
      { title: 'A direction that reaches the bound', see: 'Use the lesson’s aligned example A = diag(5, 2) and E = diag(0, −0.1). The small semi-axis decreases from 2 to 1.9, a change equal to ‖E‖₂ = 0.1, while the large one stays at 5. The lower orange dot reaches the left end of its band.',
        say: 'The bound can be attained when the perturbation has the right direction.', enter(api) { reset(api, { example: 'aligned', left: -90, axes: true, rulers: true }); api.animate({ amount: 0.1 }, 1600); } },
      { title: 'Spend the small singular value to reach rank one', see: 'Now take the lesson’s distance example A = diag(3, 1) and increase E = diag(0, −ε) until ε = 1. The orange ellipse collapses to the line segment made by A₁ = diag(3, 0). Its distance from A is 1 = σ₂(A); no matrix of rank at most 1 can be closer.',
        say: 'The distance to the nearest matrix of rank at most one is the second singular value.', enter(api) { reset(api, { example: 'distance', left: -90, axes: true, rulers: true }); api.animate({ amount: 1 }, 2600); } },
      { title: 'A budget describes an unknown matrix', see: 'Use the same visible diagonal example as the observed B = diag(3, 1); the true A is now unknown. With the declared budget δ = 0.5, the yellow bands contain each allowed true singular value and both exclude zero. Thus r_δ = 2 and every allowed A has rank 2; no orange true ellipse is drawn.',
        say: 'The observed matrix and a justified budget give a lower bound on the unknown true rank.', enter(api) { reset(api, { example: 'distance', uncertainty: true, axes: true, rulers: true, budget: 0.5 }); } },
      { title: 'Equality includes a rank-one possibility', see: 'Raise the budget to δ = 1 while holding the blue B fixed. The lower yellow band reaches zero, and the orange segment is a compatible candidate A = diag(3, 0) at distance 1. The count drops to r_δ = 1 because the comparison is strictly greater than the budget. The blue matrix itself is still a compatible rank-2 possibility.',
        say: 'A singular value equal to the budget can be removed completely.', enter(api) { reset(api, { example: 'distance', uncertainty: true, axes: true, rulers: true, budget: 0.5 }); api.animate({ budget: 1 }, 2000).then(() => api.set({ candidate: true })); } },
      { title: 'Read the count as a minimum', see: 'With B fixed and δ = 1.2, the orange rank-1 candidate and the blue rank-2 matrix both fit the budget. The formula r_δ = #{i : σᵢ(B) > δ} gives the minimum compatible rank, not the actual rank of the unknown A. Move the budget slider: at δ = 3, the orange candidate becomes the zero matrix, drawn as a point, and r_δ = 0.',
        say: 'The true rank is at least r sub delta, and the budget alone need not decide its exact value.', enter(api) { reset(api, { example: 'distance', uncertainty: true, axes: true, rulers: true, candidate: true, budget: 1 }); api.animate({ budget: 1.2 }, 1400); } }
    ],
    controls: [
      { key: 'amount', label: 'ε: known perturbation size (returns to worked A)', min: 0, max: 2, step: 0.01, change(api) { reset(api, { amount: api.state.amount, left: api.state.left, right: api.state.right, axes: true, rulers: true }); } },
      { key: 'left', label: 'left unit direction u (degrees; worked A)', min: -180, max: 180, step: 1, change(api) { reset(api, { amount: api.state.amount || 0.1, left: api.state.left, right: api.state.right, axes: true, rulers: true }); } },
      { key: 'right', label: 'right unit direction v (degrees; worked A)', min: -180, max: 180, step: 1, change(api) { reset(api, { amount: api.state.amount || 0.1, left: api.state.left, right: api.state.right, axes: true, rulers: true }); } },
      { key: 'budget', label: 'δ: uncertainty budget for B = diag(3, 1)', min: 0, max: 3.5, step: 0.01, change(api) { const budget = api.state.budget; reset(api, { example: 'distance', uncertainty: true, axes: true, rulers: true, budget, candidate: budget >= 1 }); } }
    ],
    predict: [
      { q: 'For A = diag(5, 2) and E = diag(0, −0.1), what is σ₂(A + E)?', answer: 1.9, tol: 0.0005, digits: 1, explain: 'A + E = diag(5, 1.9). Its positive diagonal entries are its singular values, so the smaller is 1.9.', reveal(api) { reset(api, { example: 'aligned', left: -90, amount: 0.1, axes: true, rulers: true }); } },
      { q: 'For the observed B = diag(3, 1), how many singular values are strictly greater than δ = 1?', answer: 1, tol: 0.005, digits: 0, explain: '3 > 1 but 1 is not greater than 1. Thus r_δ = 1, and diag(3, 0) is at distance 1.', reveal(api) { reset(api, { example: 'distance', uncertainty: true, axes: true, rulers: true, budget: 1, candidate: true }); } }
    ]
  });
})();
