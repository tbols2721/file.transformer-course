/* Lesson 050, Example A: y' = -y, y(0) = 1. The lesson calls the time step Delta. */
(function () {
  'use strict';
  const C = Viz.colors, F = (t, y) => -y;
  function data(s) {
    const N = s.mode === 'accuracy' ? 2 ** Math.round(s.power) : 4;
    const h = s.mode === 'accuracy' ? 1 / N : s.largeStep, T = N * h;
    const points = MathX.euler(F, 0, 1, h, N), exact = Math.exp(-T);
    return { N, h, T, points, exact, error: Math.abs(points[N][1] - exact) };
  }
  function start(api, power, progress, exact, error, mode, end) {
    api.set({ power, progress, exact, error, mode: mode || 'accuracy', largeStep: 2.5 });
    if (end !== undefined) api.animate({ progress: end }, 2800, 'inOut');
  }
  Viz.page({
    view: { xmin: -0.08, xmax: 1.15, ymin: -0.15, ymax: 1.2 },
    state: { power: 2, progress: 0, exact: false, error: false, mode: 'accuracy', largeStep: 2.5 },
    draw(p, s) {
      const d = data(s), ys = d.points.map(a => a[1]), lo = Math.min(0, ...ys), hi = Math.max(1, ...ys), span = hi - lo;
      p.setView({ xmin: -0.08 * d.T, xmax: 1.15 * d.T, ymin: lo - 0.15 * span, ymax: hi + 0.2 * span });
      p.clear().axes({ step: s.mode === 'accuracy' ? 0.25 : 1, xlabel: 't', ylabel: 'y' });
      const marks = [];
      for (const t of MathX.linspace(0, d.T, 11)) for (const y of MathX.linspace(lo, hi, 7)) {
        const slope = F(t, y), dx = d.T / (55 * Math.sqrt(1 + (slope * d.T / span) ** 2));
        marks.push([[t - dx, y - slope * dx], [t + dx, y + slope * dx]]);
      }
      p.segments(marks, { color: C.dim, width: 0.8, alpha: 0.4 });
      if (s.exact) {
        p.fn(t => Math.exp(-t), { from: 0, to: d.T, color: C.blue, width: 3 });
        p.text('y(t) = exp(−t)', 0.55 * d.T, hi + 0.12 * span, { color: C.blue, size: 14 });
      }
      const progress = MathX.clamp(s.progress, 0, 1) * d.N, n = Math.min(d.N, Math.floor(progress));
      const shown = d.points.slice(0, n + 1), fraction = progress - n;
      if (n < d.N && fraction > 0) shown.push([MathX.lerp(d.points[n][0], d.points[n + 1][0], fraction), MathX.lerp(d.points[n][1], d.points[n + 1][1], fraction)]);
      p.path(shown, { color: C.pink, width: d.N > 60 ? 1.5 : 2.5 });
      if (d.N <= 32) d.points.slice(1, n + 1).forEach(a => p.dot(a[0], a[1], { color: C.pink, r: 3 }));
      const tip = shown[shown.length - 1];
      p.dot(tip[0], tip[1], { color: C.pink, r: 4 });
      p.dot(0, 1, { color: C.blue, r: 5 });
      p.text('Y₀ = 1', 0, 1, { color: C.blue, dx: 10, dy: -18, size: 13 });
      if (progress > 0) p.text('Euler path', tip[0], tip[1], { color: C.pink, align: 'right', dx: -10, dy: 20, size: 13 });
      if (s.error && n === d.N) {
        p.line(d.T, d.points[d.N][1], d.T, d.exact, { color: C.yellow, width: 3 });
        p.text('e_N', d.T, (d.points[d.N][1] + d.exact) / 2, { color: C.yellow, dx: 10, size: 13 });
      }
    },
    readouts: [
      { label: 'step Δ (h in the solver)', value: s => data(s).h, digits: 6 },
      { label: 'number of steps N', value: s => data(s).N, digits: 0 },
      { label: 'end time T = NΔ', value: s => data(s).T, digits: 3 },
      { label: 'last completed Euler value Yₙ', value: s => { const d = data(s); return d.points[Math.floor(MathX.clamp(s.progress, 0, 1) * d.N)][1]; }, digits: 6 },
      { label: 'exact y(T) = exp(−T)', value: s => s.exact ? Viz.fmt(data(s).exact, 6) : 'reveal the exact curve' },
      { label: 'endpoint error e_N = |Y_N − y(T)|', value: s => s.error && s.progress >= 1 ? Viz.fmt(data(s).error, 6) : 'finish the steps and reveal error' },
      { label: 'e_N / Δ', value: s => s.error && s.progress >= 1 ? Viz.fmt(data(s).error / data(s).h, 4) : 'finish the steps and reveal error' }
    ],
    steps: [
      { title: 'Can short straight steps follow a curve?', see: 'Grey marks give the slope y′ = −y at each position, and the blue starting point is y(0) = 1. Higher marks slope downward more steeply; at y = 0 the marks are horizontal. How closely can a path made of straight steps follow this law?',
        say: 'the equation gives a slope, and the initial condition chooses a starting point.', enter(api) { start(api, 2, 0, false, false); } },
      { title: 'Follow the current slope for one step', see: 'The pink tangent segment starts at Y₀ = 1 with slope −1 and runs for Δ = 1/4. Its endpoint is Y₁ = 1 + (1/4) × (−1) = 3/4. The slope is held fixed during this step.',
        say: 'the next value is the current value plus the step times the current slope.', enter(api) { start(api, 2, 0, false, false, 'accuracy', 0.25); } },
      { title: 'Recompute the slope at each endpoint', see: 'Each new pink segment uses the slope at the previous computed endpoint. With Δ = 1/4, the values are 1, 3/4, 9/16, 27/64 and 81/256. Four steps reach the fixed end time T = 1.',
        say: 'each step multiplies the current value by three quarters.', enter(api) { start(api, 2, 0.25, false, false, 'accuracy', 1); } },
      { title: 'Measure the error against the exact curve', see: 'The blue curve is the exact solution y(t) = exp(−t). At T = 1, Euler gives Y₄ ≈ 0.316406 while y(1) ≈ 0.367879. The yellow vertical segment is the absolute endpoint error e_N ≈ 0.051473.',
        say: 'following the tangent leaves a gap because the exact solution bends.', enter(api) { start(api, 2, 1, true, true); } },
      { title: 'Halve the step and keep the same end time', see: 'Now Δ = 1/8 and N = 8, while T stays at 1. The pink path lies closer to the blue curve, and the yellow endpoint error becomes approximately 0.024271. It is near half the previous error, but the factor is not exactly one half.',
        say: 'halving the step reduces the error at the same end time.', enter(api) { start(api, 3, 0, true, true, 'accuracy', 1); } },
      { title: 'Read error per unit step', see: 'With N = 64 and Δ = 1/64, the pink path nearly follows the blue curve at T = 1. The read-out e_N/Δ ≈ 0.1851 is close to the limiting coefficient exp(−1)/2 ≈ 0.1839. This comparison concerns the accumulated endpoint error, not the defect of a single step.',
        say: 'for small steps, the endpoint error is nearly a constant times the step.', enter(api) { start(api, 6, 0, true, true, 'accuracy', 1); } },
      { title: 'A large step can turn decay into growth', see: 'The stability experiment keeps the same equation and start, but uses Δ = 2.5 for four steps to T = 10. Pink values change sign and grow because each step multiplies by 1 − Δ = −1.5; the blue solution still decays. The view refits to show the whole path; this longer interval is not an error comparison at T = 1.',
        say: 'a decaying equation can have growing numerical steps when the step is too large.', enter(api) { start(api, 2, 0, true, true, 'stability', 1); } },
      { title: 'First order means error proportional to a small step', see: 'Return to T = 1 with N = 128; the pink path and blue curve nearly coincide. For this equation, e_N = |Y_N − y(T)| and e_N/Δ tends to exp(−1)/2 as Δ tends to zero. The yellow gap is too small to judge by eye, so halve Δ and compare the read-outs at the same T.',
        say: 'at a fixed end time, halving a sufficiently small step roughly halves the error.', enter(api) { start(api, 7, 0, true, true, 'accuracy', 1); } }
    ],
    controls: [
      { key: 'power', label: 'accuracy: N = 2ᵏ, Δ = 1/N; choose k', min: 0, max: 8, step: 1 },
      { key: 'progress', label: 'fraction of the path drawn', min: 0, max: 1, step: 0.01, digits: 2 },
      { key: 'mode', label: 'experiment', type: 'choice', options: [['accuracy', 'accuracy: fixed T = 1'], ['stability', 'stability: four steps, T = 4Δ']] },
      { key: 'largeStep', label: 'stability: step Δ', min: 0.5, max: 2.5, step: 0.5, digits: 1 },
      { key: 'exact', label: 'show exact solution', type: 'check' },
      { key: 'error', label: 'show endpoint error', type: 'check' },
      { type: 'button', label: 'Halve Δ at fixed T = 1', click(api) { api.set({ mode: 'accuracy', power: Math.min(8, Math.round(api.state.power) + 1), progress: 1, exact: true, error: true }); } }
    ],
    predict: [
      { q: 'For y′ = −y and Y₀ = 1, what is Y₂ after two steps of size Δ = 1/2?', answer: 0.25, tol: 0.0005, digits: 2,
        explain: 'Each step multiplies by 1 − 1/2 = 1/2. Thus Y₂ = (1/2)² = 1/4 = 0.25.', reveal(api) { start(api, 1, 0, true, true, 'accuracy', 1); } },
      { q: 'For y′ = −y and Y₀ = 1, what is Y₁ after one step of size Δ = 2.5?', answer: -1.5, tol: 0.005, digits: 1,
        explain: 'Y₁ = 1 + 2.5 × (−1) = −1.5. The exact positive solution does not change sign.', reveal(api) { start(api, 2, 0, true, false, 'stability', 0.25); } }
    ]
  });
})();
