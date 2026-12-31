/* Lesson 065: the defining properties of signed area, with the lesson's columns. */
(function () {
  'use strict';
  const C = Viz.colors, add = (u, v) => u.map((x, i) => x + v[i]), scale = (c, u) => u.map(x => c * x);
  const det = (u, v) => MathX.mat2.det([[u[0], v[0]], [u[1], v[1]]]);
  const base = { ax: 3, ay: 1, bx: 1, by: 2, c: 1, t: 0, fill: 1, mode: 'free', drag: -1 };
  function columns(s) {
    let u = [s.ax, s.ay], v = [s.bx, s.by];
    if (s.mode === 'scale') u = scale(s.c, u);
    if (s.mode === 'add') u = add(u, scale(s.t, [1, -1]));
    if (s.mode === 'shear') v = add(v, scale(s.t, u));
    return [u, v];
  }
  const reset = (api, values) => api.set(Object.assign({}, base, values));
  function shape(p, u, v, color, origin, opacity) {
    const o = origin || [0, 0];
    p.path([o, add(o, u), add(add(o, u), v), add(o, v)], { close: true, color, fill: color, fillAlpha: opacity, width: 2 });
  }
  Viz.page({
    view: { xmin: -0.6, xmax: 9.1, ymin: -0.6, ymax: 5.6, equal: true },
    state: Object.assign({}, base, { fill: 0 }),
    draw(p, s) {
      const [u, v] = columns(s), b = p.bounds(), top = b.ymax - 0.08 * (b.ymax - b.ymin);
      p.clear().grid({ step: 1 }).axes({ step: 1, xlabel: 'x', ylabel: 'y' });
      if (s.mode === 'add') {
        shape(p, [3, 1], v, C.teal, [0, 0], 0.18);
        shape(p, scale(s.t, [1, -1]), v, C.orange, [3, 1], 0.2);
        p.arrow(3, 1, 3 + s.t, 1 - s.t, { color: C.orange });
        p.text('t w', 3 + s.t, 1 - s.t, { color: C.orange, dx: 12, dy: 17 });
      } else if (s.mode === 'scale' || s.mode === 'shear') {
        shape(p, [3, 1], [1, 2], C.dim, [0, 0], 0.04);
      }
      if (s.fill > 0) shape(p, u, v, C.blue, [0, 0], 0.18 * s.fill);
      if (s.mode === 'shear') p.line(1, 2, 4, 3, { color: C.dim, dash: [4, 4] });
      p.arrow(0, 0, u[0], u[1], { color: C.teal, width: 3 });
      p.arrow(0, 0, v[0], v[1], { color: C.orange, width: 3 });
      p.dot(u[0], u[1], { color: C.teal, r: 9, ring: true });
      p.dot(v[0], v[1], { color: C.orange, r: 9, ring: true });
      p.text('column 1', u[0], u[1], { color: C.teal, dx: 12, dy: 17 });
      p.text('column 2', v[0], v[1], { color: C.orange, dx: -12, dy: -18, align: 'right' });
      p.text('det = ' + Viz.fmt(det(u, v), 3), b.xmin + 0.5 * (b.xmax - b.xmin), top, { color: C.yellow, align: 'center', size: 19 });
      if (s.mode === 'add') p.text('5 + ' + Viz.fmt(3 * s.t, 3) + ' = ' + Viz.fmt(det(u, v), 3), 5.8, 1.2, { color: C.yellow });
    },
    readouts: [
      { label: 'column 1', value: s => columns(s)[0].map(x => Viz.fmt(x, 3)).join(', ') },
      { label: 'column 2', value: s => columns(s)[1].map(x => Viz.fmt(x, 3)).join(', ') },
      { label: 'signed area det(A)', value: s => det(...columns(s)), digits: 3 },
      { label: 'area |det(A)|', value: s => Math.abs(det(...columns(s))), digits: 3 },
      { label: 'det(Aᵀ)', value: s => { const [u, v] = columns(s); return MathX.mat2.det(MathX.mat2.transpose([[u[0], v[0]], [u[1], v[1]]])); }, digits: 3 }
    ],
    steps: [
      { title: 'Which rules should signed area obey?', see: 'The teal arrow is column u = (3, 1); the orange arrow is column v = (1, 2). What should happen to their signed area when one column changes? Drag either ringed tip to choose other columns; the coordinate grid stays fixed.',
        say: 'I hold one column fixed and ask how the signed area changes with the other.', enter(api) { reset(api, { fill: 0 }); } },
      { title: 'Close the parallelogram', see: 'The blue parallelogram has corners 0, u, u + v and v. Its signed area is 3 × 2 − 1 × 1 = 5. The turn from teal to orange is counter-clockwise, so the sign is positive.',
        say: 'The determinant of these columns is five, the positive signed area.', enter(api) { reset(api, { fill: 0 }); api.animate({ fill: 1 }, 900); } },
      { title: 'Fix the unit of area', see: 'The columns move to e₁ = (1, 0) and e₂ = (0, 1). Their blue parallelogram is the unit square, with determinant 1. This is the normalization property.',
        say: 'The determinant of the identity is one.', enter(api) { reset(api); api.animate({ ax: 1, ay: 0, bx: 0, by: 1 }, 1400); } },
      { title: 'Scale one column', see: 'The orange column stays at v while the teal column grows to c u, with c = 2.5. The blue area reaches 12.500; the grey outline keeps the starting shape. Scaling one column multiplies the determinant by the same factor.',
        say: 'Scaling one column by five halves multiplies the determinant by five halves.', enter(api) { reset(api, { mode: 'scale' }); api.animate({ c: 2.5 }, 2200); } },
      { title: 'Add inside one column', see: 'Keep v fixed and add w = (1, −1) to u. The teal region has signed area 5 and the translated orange region has signed area 3; the blue outline for u + w has signed area 8. They share a side parallel to v, but the shaded pieces do not tile the blue outline. Their signed heights, and therefore their signed areas, add.',
        say: 'The determinant of u plus w and v equals the determinant of u and v plus the determinant of w and v.', enter(api) { reset(api, { mode: 'add', fill: 0.3 }); api.animate({ t: 1 }, 2000); } },
      { title: 'Slide a side: a shear', see: 'Keep the teal column u fixed and move orange from v to v + u along the dotted line. The blue shape changes while its signed area stays 5. Multilinearity gives det(u, v + t u) = det(u, v) + t det(u, u), and the equal-column term is zero.',
        say: 'Adding a multiple of one column to a different column leaves the determinant unchanged.', enter(api) { reset(api, { mode: 'shear' }); api.animate({ t: 1 }, 2300); } },
      { title: 'Exchange the order', see: 'The teal and orange columns exchange places. The finished blue region is the same region as before the exchange, but its determinant is −5. During the motion the arrows meet and the area passes through zero.',
        say: 'Exchanging two columns changes the sign of the determinant.', enter(api) { reset(api); api.animate({ ax: 1, ay: 2, bx: 3, by: 1 }, 2200); } },
      { title: 'Dependent columns make the area zero', see: 'The columns finish at (2, 1) and (4, 2): the second is twice the first, so the parallelogram collapses to a line and det(A) = 0. For a two-by-two matrix, zero signed area is equivalent to dependent columns, including a zero column. The transpose read-out checks det(Aᵀ) = det(A); transposing exchanges rows and columns, so the same operation rules hold for rows.',
        say: 'The determinant is linear in each column, zero on equal columns, and one on the identity.', enter(api) { reset(api); api.animate({ ax: 2, ay: 1, bx: 4, by: 2 }, 2200); } }
    ],
    controls: [
      { key: 'c', label: 'scale column u by c (lesson columns)', min: 0, max: 2.5, step: 0.05, change(api) { reset(api, { c: api.state.c, mode: 'scale' }); } },
      { key: 't', label: 'shear v + t u (lesson columns)', min: 0, max: 1, step: 0.02, change(api) { reset(api, { t: api.state.t, mode: 'shear' }); } },
      { type: 'button', label: 'Restore u and v', click(api) { reset(api); } }
    ],
    predict: [
      { q: 'For u = (3, 1), v = (1, 2), what is det(2u, v)?', answer: 10, tol: 0.005, digits: 0,
        explain: 'det(u, v) = 3 × 2 − 1 × 1 = 5. Scaling one column gives 2 × 5 = 10.', reveal(api) { reset(api, { mode: 'scale' }); api.animate({ c: 2 }, 1000); } },
      { q: 'For u = (3, 1), v = (1, 2) and w = (1, −1), what is det(u + w, v)?', answer: 8, tol: 0.005, digits: 0,
        explain: 'u + w = (4, 0), so 4 × 2 − 1 × 0 = 8. Equivalently, 5 + 3 = 8.', reveal(api) { reset(api, { mode: 'add', fill: 0.3 }); api.animate({ t: 1 }, 1000); } }
    ],
    init(api) {
      api.plot.onDrag((x, y, phase) => {
        if (phase === 'up') { api.set({ drag: -1 }); return; }
        const [u, v] = columns(api.state), p = api.plot;
        if (phase === 'down') {
          const d = [u, v].map(a => Math.hypot(p.sx(x) - p.sx(a[0]), p.sy(y) - p.sy(a[1])));
          if (Math.min(...d) > 22) return;
          reset(api, { ax: u[0], ay: u[1], bx: v[0], by: v[1], drag: d[0] <= d[1] ? 0 : 1 });
        }
        if (api.state.drag < 0) return;
        const other = api.state.drag === 0 ? v : u;
        const xx = MathX.clamp(x, 0, 8.5 - other[0]), yy = MathX.clamp(y, 0, 5 - other[1]);
        const values = api.state.drag === 0 ? { ax: xx, ay: yy } : { bx: xx, by: yy };
        api.set(values);
      });
    }
  });
})();
