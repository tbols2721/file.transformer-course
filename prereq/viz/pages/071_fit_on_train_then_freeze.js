/* Lesson 071: saved PCA state, leakage, and a deterministic covariance-budget experiment. */
(function () {
  'use strict';
  const C = Viz.colors, four = [[2, 2], [-2, -2], [1, -1], [-1, 1]], five = [[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]];
  const R = [[0.8, -0.6], [0.6, 0.8]], dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  function fit(rows, held, weight) {
    const n = rows.length + weight, all = rows.concat([held]), w = rows.map(() => 1).concat([weight]);
    const mean = [0, 1].map(j => all.reduce((v, row, i) => v + w[i] * row[j], 0) / n);
    const S = [0, 1].map(j => [0, 1].map(k => all.reduce((v, row, i) => v + w[i] * (row[j] - mean[j]) * (row[k] - mean[k]), 0) / (n - 1)));
    const e = MathX.mat2.eig(S), v = e.vectors[0], z = dot(held.map((x, j) => x - mean[j]), v);
    const foot = mean.map((x, j) => x + z * v[j]);
    return { mean, v, z, foot, e, error: held.reduce((v, x, j) => v + (x - foot[j]) ** 2, 0) };
  }
  const base = { table: 'four', fit: false, held: false, leak: false, weight: 0, budget: false, delta: 0, a: 2 };
  const rows = s => s.table === 'four' ? four : five, held = s => s.table === 'four' ? [3, 1] : [5, 6];
  const fitted = s => fit(rows(s), held(s), s.weight);
  function uncertainty(s) {
    // Shear the four outcomes in their principal coordinates. E has norm exactly delta.
    const t = s.delta / Math.sqrt(1 + s.delta), g = s.a * s.a - 1;
    const e = MathX.mat2.eig([[s.a * s.a + t * t, t], [t, 1]]), v = MathX.mat2.apply(R, e.vectors[0]);
    const bound = g > s.delta ? Math.min(1, s.delta / (g - s.delta)) : null;
    return { t, g, v, bound, sine: Math.abs(0.8 * v[1] - 0.6 * v[0]) };
  }
  function enter(api, values, target) { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 1800, 'inOut'); }
  function line(p, center, v, color, dash) { p.line(center[0] - 3.5 * v[0], center[1] - 3.5 * v[1], center[0] + 3.5 * v[0], center[1] + 3.5 * v[1], { color, dash, width: 2 }); }
  Viz.page({
    view: { xmin: -4, xmax: 8, ymin: -4, ymax: 7, equal: true }, state: Object.assign({}, base),
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      p.clear().grid({ step: 1 }).axes({ step: 2, xlabel: 'feature 0', ylabel: 'feature 1', ticks: false });
      const title = text => p.text(text, b.xmin + w / 2, b.ymax - 0.035 * h, { align: 'center', size: 14 });
      if (s.budget) {
        const q = uncertainty(s), angle = Math.atan2(0.6, 0.8), half = q.bound === null ? Math.PI / 2 : Math.asin(q.bound);
        for (const sign of [0, Math.PI]) {
          const fan = [[0, 0]].concat(MathX.linspace(angle + sign - half, angle + sign + half, 65).map(t => [3.25 * Math.cos(t), 3.25 * Math.sin(t)]));
          p.path(fan, { close: true, fill: q.bound === null ? C.dim : C.yellow, fillAlpha: 0.13, width: 0 });
        }
        for (const x of [-s.a, s.a]) for (const y of [-1, 1]) {
          const before = MathX.mat2.apply(R, [x, y]), after = MathX.mat2.apply(R, [x + q.t * y, y]);
          p.line(...before, ...after, { color: C.dim, width: 1 });
          p.dot(...before, { color: C.blue, ring: true, r: 5 }); p.dot(...after, { color: C.orange, r: 4 });
        }
        line(p, [0, 0], [0.8, 0.6], C.teal, [5, 4]); line(p, [0, 0], q.v, C.orange);
        title(q.bound === null ? 'g ≤ δ: the angle theorem does not apply' : q.bound === 1 ? 'δ ≥ g/2: the bound allows every line' : 'Yellow cone: sin∠(u, û) ≤ δ/(g − δ)');
        p.text('Known population; each blue outcome has probability 1/4', b.xmin + w / 2, b.ymin + 0.08 * h, { align: 'center', color: C.dim, size: 12 });
      } else {
        const f = fitted(s), frozen = fit(rows(s), held(s), 0), color = s.weight > 0 ? C.orange : C.teal;
        if (s.fit) {
          if (s.weight > 0) { line(p, frozen.mean, frozen.v, C.teal, [5, 4]); p.dot(...frozen.mean, { color: C.teal, ring: true }); }
          line(p, f.mean, f.v, color); p.dot(...f.mean, { color, r: 7 });
          p.text('μ̂', ...f.mean, { color, dx: -12, dy: 18, align: 'right' });
        }
        rows(s).forEach(v => p.dot(...v, { color: C.blue, r: 6 }));
        if (s.held) {
          const x = held(s); p.dot(...x, { color: C.purple, r: 7 }); p.text('held-out x', ...x, { color: C.purple, dx: 10, dy: -14 });
          p.arrow(...f.mean, ...x, { color: C.dim, width: 1 });
          p.line(...x, ...f.foot, { color: C.dim, dash: [4, 4] }); p.arrow(...f.mean, ...f.foot, { color: C.yellow, width: 4 });
          p.text('z v₁', ...f.foot, { color: C.yellow, dx: 10, dy: -16 });
        }
        title(s.weight > 0 ? 'Refitting: the held-out row changes the saved state' : s.fit ? 'Fit on training rows; keep μ̂ and v₁' : 'Which rows may choose the coordinate system?');
        p.text('Raw feature units; sample covariance uses divisor n − 1', b.xmin + w / 2, b.ymin + 0.08 * h, { color: C.dim, align: 'center', size: 12 });
      }
    },
    readouts: [
      { label: 'μ̂ (training or weighted refit)', value: s => s.budget ? 'population mean (0, 0)' : fitted(s).mean.map(v => Viz.fmt(v, 4)).join(', ') },
      { label: 'v₁ / û', value: s => (s.budget ? uncertainty(s).v : fitted(s).v).map(v => Viz.fmt(v, 4)).join(', ') },
      { label: 'held-out score z', value: s => s.budget || !s.held ? 'not shown' : fitted(s).z, digits: 4 },
      { label: 'held-out squared residual', value: s => s.budget || !s.held ? 'not shown' : fitted(s).error, digits: 4 },
      { label: 'λ₁, λ₂ (current fit / true population)', value: s => (s.budget ? [s.a * s.a, 1] : fitted(s).e.values).map(v => Viz.fmt(v, 4)).join(', ') },
      { label: '‖E‖₂ = δ; true gap g', value: s => s.budget ? Viz.fmt(s.delta, 4) + '; ' + Viz.fmt(uncertainty(s).g, 4) : 'no population claim' },
      { label: 'actual sine; sine bound', value: s => s.budget ? Viz.fmt(uncertainty(s).sine, 4) + '; ' + (uncertainty(s).bound === null ? 'inapplicable' : Viz.fmt(uncertainty(s).bound, 4)) : 'no population claim' }
    ],
    steps: [
      { title: 'Choose the fitting rows', see: 'The blue dots are the lesson’s four training rows: (2, 2), (−2, −2), (1, −1), (−1, 1). Which rows may choose the coordinate system for a future point?', say: 'The training rows choose the coordinate system.', enter(api) { enter(api, {}); } },
      { title: 'Fit the mean and the top line', see: 'The teal mean is at the origin, and the teal line follows v₁ = (1, 1)/√2. Its projected sample variance is 16/3, the largest possible; the perpendicular variance is 4/3. The line describes training variation, not prediction quality.', say: 'The first direction maximizes projected sample variance.', enter(api) { enter(api, { fit: true }); } },
      { title: 'Transform without fitting again', see: 'The purple held-out row is (3, 1). The grey arrow subtracts the stored mean, and the yellow arrow reaches its projection (2, 2). The score is 2√2 and the grey discarded segment has squared length 2; the teal state stays fixed.', say: 'Subtract the training mean and project on the frozen training direction.', enter(api) { enter(api, { fit: true, held: true }); } },
      { title: 'The lesson’s leakage table', see: 'Now the blue dots are the lesson’s five-row table and purple is (5, 6). The teal mean is (4, 3), with v₁ = (2, 1)/√5. The frozen squared residual is 5; all features keep their raw units.', say: 'Save the fitted mean, the direction, and the scale choice.', enter(api) { enter(api, { table: 'five', fit: true, held: true }); } },
      { title: 'Let the held-out row leak into the fit', see: 'The held-out row’s fitting weight grows from zero to one. The orange mean and direction move away from the dashed teal training fit, and the yellow coordinate changes. At the end the squared residual is 2.1368, but that row helped choose the transform.', say: 'A smaller leaked error is not a held-out measurement.', enter(api) { enter(api, { table: 'five', fit: true, held: true, leak: true }, { weight: 1 }); } },
      { title: 'Supply a known covariance budget', see: 'This is a separate population experiment: blue rings are the lesson’s four equally likely outcomes with spreads (2, 1). A shear moves them to orange dots and changes covariance by operator norm δ, which grows to 0.3. The true teal direction stays fixed; the yellow cone uses the known gap g = 3, not a gap guessed from a sample. This is a deterministic sensitivity check, not a sampling confidence claim.', say: 'A supplied covariance budget and a true gap bound the turning of the top line.', enter(api) { enter(api, { budget: true }, { delta: 0.3 }); } },
      { title: 'Close the eigenvalue gap', see: 'The first spread falls from 2 to 1.1 while δ stays 0.3. The yellow cone widens, then permits every line; when g falls below δ it turns grey because the theorem no longer applies. The orange direction is one perturbation, not the worst possible one.', say: 'A small covariance change need not identify a direction when the gap is small.', enter(api) { enter(api, { budget: true, delta: 0.3 }, { a: 1.1 }); } },
      { title: 'State exactly what is bounded', see: 'Restore spreads (2, 1) and increase δ to 1. The yellow cone has half-angle 30 degrees because δ/(g − δ) = 1/2. The bound concerns an unoriented line and requires g > δ; it does not certify an arbitrary fitted data set or a rounded eigensolver.', say: 'The sine of the line angle is at most delta over g minus delta, when g is greater than delta.', enter(api) { enter(api, { budget: true, delta: 0.3 }, { delta: 1 }); } }
    ],
    controls: [
      { key: 'table', label: 'training example', type: 'choice', options: [['four', 'four-row example'], ['five', 'five-row leakage example']], change(api) { enter(api, { table: api.state.table, fit: true, held: true }); } },
      { key: 'leak', label: 'include the held-out row in the fit', type: 'check', change(api) { api.set({ budget: false, fit: true, held: true }); api.animate({ weight: api.state.leak ? 1 : 0 }, 1200, 'inOut'); } },
      { key: 'delta', label: 'population covariance budget δ', min: 0, max: 1.4, step: 0.01, change(api) { api.set({ budget: true }); } },
      { key: 'a', label: 'population spread a (other spread = 1)', min: 1.1, max: 2, step: 0.01, change(api) { api.set({ budget: true }); } }
    ],
    predict: [
      { q: 'Four training rows: μ̂ = (0, 0), v₁ = (1, 1)/√2. What is the score of held-out (3, 1)?', answer: 2 * Math.sqrt(2), tol: 0.001, digits: 4, explain: 'z = (3 + 1)/√2 = 2√2.', reveal(api) { enter(api, { fit: true, held: true }); } },
      { q: 'With true gap g = 3 and budget δ = 1, what is the sine bound δ/(g − δ)?', answer: 0.5, tol: 0.001, digits: 4, explain: '1/(3 − 1) = 1/2. Its arcsine is 30 degrees.', reveal(api) { enter(api, { budget: true, delta: 1 }); } }
    ]
  });
})();
