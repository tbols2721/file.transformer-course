/* Lesson 070: column mixing, then the same Jacobi move in a cyclic sweep. */
(function () {
  'use strict';
  const C = Viz.colors, A = [[3, 4], [-12 / 5, 9 / 5]], theta = Math.atan(3 / 4) * 180 / Math.PI;
  const count = s => MathX.clamp(Math.round(s.k), 0, 9);
  function pair(degrees) {
    const B = MathX.mat2.mul(A, MathX.mat2.rotation(-degrees * Math.PI / 180));
    const a = [B[0][0], B[1][0]], b = [B[0][1], B[1][1]];
    return { a, b, gamma: a[0] * b[0] + a[1] * b[1], lengths: [Math.hypot(...a), Math.hypot(...b)] };
  }
  const dot = (a, b) => a.reduce((v, x, i) => v + x * b[i], 0);
  const columns = [[4, 1, 0, 2], [0, 3, 1, 1], [2, 0, 1, 3]], order = [[0, 1], [0, 2], [1, 2]];
  function sweeps() {
    const cols = columns.map(a => a.slice()), rows = [];
    const save = (pivot, gamma) => rows.push({ pivot, gamma, energy: 2 * order.reduce((v, [i, j]) => v + dot(cols[i], cols[j]) ** 2, 0), lengths: cols.map(a => Math.hypot(...a)).sort((a, b) => b - a) });
    save('none', 0);
    for (let k = 0; k < 9; k++) {
      const [i, j] = order[k % 3], a = cols[i], b = cols[j], gamma = dot(a, b), d = (dot(b, b) - dot(a, a)) / 2;
      const t = gamma === 0 ? 0 : d === 0 ? 1 : Math.sign(d) * gamma / (Math.abs(d) + Math.hypot(d, gamma));
      const c = 1 / Math.sqrt(1 + t * t), sn = t * c;
      cols[i] = a.map((v, h) => c * v - sn * b[h]); cols[j] = a.map((v, h) => sn * v + c * b[h]);
      save((i + 1) + ',' + (j + 1), gamma);
    }
    return rows;
  }
  const history = sweeps();
  Viz.page({
    view: { xmin: 0, xmax: 16, ymin: -5, ymax: 5, equal: true, margin: 0 },
    state: { angle: 0, chart: false, mode: 'pair', k: 0 },
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin;
      const X = u => b.xmin + u * W, Y = v => b.ymin + v * H;
      if (s.mode === 'sweep') {
        const k = MathX.clamp(Math.round(s.k), 0, history.length - 1);
        const x = j => X(0.12 + 0.80 * j / 9), y = e => Y(0.17 + 0.64 * (Math.max(-30, Math.log10(Math.max(e, 1e-30))) + 30) / 33);
        p.text('Cyclic sweeps: ℰ = Σᵢ≠ⱼ gᵢⱼ²', X(0.5), Y(0.93), { color: C.yellow, align: 'center' });
        [0, -10, -20, -30].forEach(e => {
          p.line(x(0), y(10 ** e), x(9), y(10 ** e), { color: C.grid, width: 1 });
          p.text(({ 0: '1', '-10': '10⁻¹⁰', '-20': '10⁻²⁰', '-30': '≤ 10⁻³⁰' })[e], x(0), y(10 ** e), { color: C.dim, align: 'right', dx: -8, size: 12 });
        });
        [0, 3, 6, 9].forEach(j => { p.line(x(j), Y(0.17), x(j), Y(0.81), { color: C.grid, width: 1 }); p.text(String(j), x(j), Y(0.11), { color: C.dim, align: 'center' }); });
        p.path(history.slice(0, k + 1).map((r, j) => [x(j), y(r.energy)]), { color: C.blue, width: 2 });
        history.slice(0, k + 1).forEach((r, j) => p.dot(x(j), y(r.energy), { color: j === k ? C.yellow : C.blue, r: j === k ? 6 : 3 }));
        p.text('rotations k · each group of 3 is one sweep', X(0.5), Y(0.04), { color: C.dim, align: 'center', size: 12 });
        return;
      }
      const r = pair(s.angle), scale = Math.min(0.41 * W / 6.5, 0.70 * H / 7), ox = X(0.08) + scale, oy = Y(0.5);
      const at = v => [ox + scale * v[0], oy + scale * v[1]];
      p.line(...at([-1, 0]), ...at([5.4, 0]), { color: C.grid, width: 1 });
      p.line(...at([0, -3.4]), ...at([0, 3.4]), { color: C.grid, width: 1 });
      p.arrow(ox, oy, ...at(r.a), { color: C.teal, width: 3 }); p.arrow(ox, oy, ...at(r.b), { color: C.orange, width: 3 });
      p.text('a′', ...at(r.a), { color: C.teal, dx: -12, dy: 16 }); p.text('b′', ...at(r.b), { color: C.orange, dx: 8, dy: -15 });
      p.text('a′ = ca − sb; b′ = sa + cb', X(0.27), Y(0.93), { align: 'center', size: 13 });
      p.text('‖a′‖² + ‖b′‖² = 34', X(0.27), Y(0.08), { color: C.dim, align: 'center', size: 13 });
      if (Math.abs(r.gamma) < 1e-10) {
        const u = r.a.map(v => 0.35 * v / r.lengths[0]), v = r.b.map(z => 0.35 * z / r.lengths[1]);
        p.path([at(u), at([u[0] + v[0], u[1] + v[1]]), at(v)], { color: C.yellow, width: 2 });
      }
      if (s.chart) {
        const x = t => X(0.59 + 0.34 * (t + 45) / 90), y = g => Y(0.50 + 0.30 * g / 8);
        p.line(x(-45), y(0), x(45), y(0), { color: C.dim, width: 1 });
        p.path(MathX.linspace(-45, 45, 181).map(t => [x(t), y(pair(t).gamma)]), { color: C.blue, width: 2 });
        p.line(x(theta), Y(0.17), x(theta), Y(0.83), { color: C.dim, dash: [4, 4], width: 1 });
        p.dot(x(s.angle), y(r.gamma), { color: C.yellow, r: 6 }); p.dot(x(theta), y(0), { color: C.yellow, ring: true, r: 8 });
        p.text('γ′ = a′·b′', X(0.76), Y(0.93), { color: C.blue, align: 'center' });
        p.text('θ: −45° to 45°', X(0.76), Y(0.08), { color: C.dim, align: 'center', size: 13 });
        p.text('0', x(-45), y(0), { color: C.dim, dx: -14 });
      }
    },
    readouts: [
      { label: 'θ (degrees)', value: s => s.mode === 'pair' ? Viz.fmt(s.angle, 4) : 'sweep: automatic angles' },
      { label: 'γ′ = a′·b′', value: s => s.mode === 'pair' ? Viz.fmt(pair(s.angle).gamma, 6) : 'see ℰ for all pairs' },
      { label: 'column lengths', value: s => (s.mode === 'pair' ? pair(s.angle).lengths : history[count(s)].lengths).map(v => Viz.fmt(v, 6)).join(', ') },
      { label: 'ℰ (pairs counted twice)', value: s => s.mode === 'pair' ? Viz.fmt(2 * pair(s.angle).gamma ** 2, 6) : history[count(s)].energy.toExponential(6) },
      { label: 'rotation k; last pair', value: s => s.mode === 'pair' ? 'one pair only' : count(s) + '; ' + history[count(s)].pivot },
      { label: 'last predicted drop 2γ²', value: s => s.mode === 'pair' || count(s) === 0 ? '—' : (2 * history[count(s)].gamma ** 2).toExponential(6) }
    ],
    steps: [
      { title: 'Can mixing make these columns perpendicular?', see: 'The teal arrow is a = (3, −12/5); the orange arrow is b = (4, 9/5). They are the columns of the lesson’s A, with dot product 7.680000. What mixture makes that dot product zero?', say: 'I want to choose a mixture that makes the columns perpendicular.', enter(api) { api.set({ angle: 0, chart: false, mode: 'pair', k: 0 }); } },
      { title: 'Watch the dot product change', see: 'The blue curve gives γ′ for every angle on the slider; yellow marks the current value and the exact root. The arrows change because each new column mixes both old columns, not because the output plane turns. The squared lengths still add to 34.', say: 'The column lengths may change, but their squared lengths have a fixed sum.', enter(api) { api.set({ angle: 0, chart: true, mode: 'pair', k: 0 }); api.animate({ angle: 20 }, 1400, 'inOut'); } },
      { title: 'Choose the lesson’s angle', see: 'At θ = atan(3/4), displayed as 36.8699 degrees, c = 4/5 and s = 3/5. The teal column becomes (0, −3), the orange column becomes (5, 0), and γ′ is exactly zero in the hand calculation. Their lengths 3 and 5 are the singular values; floating-point readouts are rounded.', say: 'When the columns are perpendicular, their lengths give the singular values.', enter(api) { api.set({ angle: 0, chart: true, mode: 'pair', k: 0 }); api.animate({ angle: theta }, 2200, 'inOut'); } },
      { title: 'A turn is not enough: choose the root', see: 'Continue to 45 degrees: γ′ becomes −2.240000, so the columns are no longer perpendicular. The yellow point passes the ringed root and goes below the axis. An arbitrary rotation does not finish Jacobi’s task.', say: 'The dot product must be zero, so I must choose the angle rather than any turn.', enter(api) { api.set({ angle: theta, chart: true, mode: 'pair', k: 0 }); api.animate({ angle: 45 }, 1600, 'inOut'); } },
      { title: 'The energy of the pair', see: 'Return to the exact root from the original columns. For this pair, ℰ = 2γ² starts at 117.964800 and ends at zero in exact arithmetic. The factor 2 counts the two off-diagonal positions in the Gram matrix.', say: 'The energy is twice the squared dot product for a single pair.', enter(api) { api.set({ angle: 0, chart: true, mode: 'pair', k: 0 }); api.animate({ angle: theta }, 2200, 'inOut'); } },
      { title: 'More columns: start a sweep', see: 'Now use the lesson’s separate matrix with rows (4,0,2), (1,3,0), (0,1,1), (2,1,3). Blue will trace ℰ after each rotation; yellow marks the current rotation on a logarithmic vertical axis. Its initial energy is 474; values below the plotted floor are placed on that floor.', say: 'With more columns I track the sum of every squared off-diagonal dot product.', enter(api) { api.set({ angle: 0, chart: true, mode: 'sweep', k: 0 }); } },
      { title: 'Visit every pair once', see: 'One sweep visits pairs (1,2), (1,3), (2,3), in that order. The blue trace falls at each selected rotation; the readout predicts the drop as 2γ² from the selected pair before it moves. A later rotation can disturb a previously cleared pair.', say: 'A sweep visits every pair once, but it may need another sweep.', enter(api) { api.set({ angle: 0, chart: true, mode: 'sweep', k: 0 }); api.animate({ k: 3 }, 2400, 'inOut'); } },
      { title: 'Energy falls; say what was established', see: 'Continue through 3 sweeps, or 9 rotations. In exact arithmetic each rotation obeys ℰ_next = ℰ − 2γ²; this computed trace reaches rounding level. The geometric largest-pair bound in the lesson does not apply to this cyclic order, and this experiment is not a proof of sweep convergence.', say: 'The energy measures the remaining column dot products; the sweep trace is a measurement.', enter(api) { api.set({ angle: 0, chart: true, mode: 'sweep', k: 3 }); api.animate({ k: 9 }, 3600, 'inOut'); } }
    ],
    controls: [
      { key: 'angle', label: 'mixing angle θ (degrees)', min: -45, max: 45, step: 0.1, change(api) { api.set({ mode: 'pair', chart: true }); } },
      { type: 'button', label: 'Use θ = atan(3/4)', click(api) { api.set({ mode: 'pair', chart: true }); api.animate({ angle: theta }, 1000, 'inOut'); } },
      { key: 'k', label: 'sweep rotations completed', min: 0, max: 9, step: 1, change(api) { api.set({ mode: 'sweep' }); } }
    ],
    predict: [
      { q: 'At 45 degrees, γ′ = (14.76 − 19.24)/2 = −2.24. What is ℰ = 2(γ′)²?', answer: 2 * 2.24 ** 2, tol: 0.000001, digits: 6, explain: '2 × (−2.24)² = 2 × 5.0176 = 10.035200; both Gram off-diagonal entries count.', reveal(api) { api.set({ mode: 'pair', chart: true, angle: 45, k: 0 }); } },
      { q: 'With c = 4/5 and s = 3/5, what is the length of a′ = ca − sb?', answer: 3, tol: 0.000001, digits: 0, explain: 'a′ = (12/5 − 12/5, −48/25 − 27/25) = (0, −3). Its length is √9 = 3.', reveal(api) { api.set({ mode: 'pair', chart: true, angle: 0, k: 0 }); api.animate({ angle: theta }, 1600, 'inOut'); } }
    ]
  });
})();
