/* Lesson 076: A = [[2, 1], [1, 2]], multiply, normalise, and the missing-component failure. */
(function () {
  'use strict';
  const C = Viz.colors, A = [[2, 1], [1, 2]];
  const defaults = { start: 0, k: 0, mode: 'bare', motion: 1 };
  const unit = v => { const n = Math.hypot(...v); return v.map(t => t / n); };
  function vector(s, k) {
    // Construct the two exact eigenlines explicitly: trigonometric rounding must not plant a top component.
    let v = s.start === -45 ? [1, -1] : s.start === 45 ? [1, 1] :
      [Math.cos(s.start * Math.PI / 180), Math.sin(s.start * Math.PI / 180)];
    v = unit(v);
    for (let i = 0; i < k; i++) v = unit(MathX.mat2.apply(A, v));
    return v;
  }
  const count = s => Math.round(s.k);
  const angle = v => Math.atan2(Math.abs(v[0] - v[1]), Math.abs(v[0] + v[1])) * 180 / Math.PI;
  const rho = v => { const y = MathX.mat2.apply(A, v); return (v[0] * y[0] + v[1] * y[1]) / (v[0] ** 2 + v[1] ** 2); };
  function ratio(s) {
    const k = count(s); if (!k) return 'no previous angle';
    const previous = angle(vector(s, k - 1));
    return previous === 0 ? 'already on the top eigenline' : angle(vector(s, k)) / previous;
  }
  const enter = (api, values, animate) => {
    api.set(Object.assign({}, defaults, values));
    if (animate) api.animate({ motion: 1 }, 2600, 'inOut');
  };
  const explore = api => api.set({ mode: 'ready', motion: 1 });
  Viz.page({
    view: { xmin: -1.4, xmax: 2.65, ymin: -1.4, ymax: 2.65, equal: true },
    state: Object.assign({}, defaults),
    draw(p, s) {
      const k = count(s), x = vector(s, k), normalising = s.mode === 'normalise';
      const before = vector(s, normalising ? Math.max(0, k - 1) : k), y = MathX.mat2.apply(A, before);
      p.clear().grid({ step: 0.5 }).axes({ ticks: false, xlabel: 'first coordinate', ylabel: 'second coordinate' });
      p.circle(0, 0, 1, { color: C.dim, width: 1 });
      p.text('unit circle', -0.95, -0.75, { color: C.dim, dy: 20, size: 12 });
      p.text('A = [[2, 1], [1, 2]]', -1.05, 2.35, { color: C.blue, size: 14 });
      if (s.mode !== 'bare') {
        p.line(-1.15, -1.15, 2.25, 2.25, { color: C.yellow, width: 1.5, dash: [6, 5] });
        p.line(-0.85, 0.85, 0.85, -0.85, { color: C.dim, width: 1, dash: [2, 5] });
        p.text('q₁: λ₁ = 3', 1.6, 1.6, { color: C.yellow, dy: -20 });
        p.text('q₂: λ₂ = 1', -0.8, 0.8, { color: C.dim, dx: -8, dy: -18, size: 12 });
      }
      if (s.mode === 'multiply' || normalising) {
        const tip = s.mode === 'multiply' ? before.map((v, i) => MathX.lerp(v, y[i], s.motion)) : y;
        p.arrow(0, 0, ...tip, { color: C.orange, width: 2, dash: normalising ? [5, 5] : [] });
        p.text('y = Ax', ...y, { color: C.orange, dx: 10, dy: -15 });
      }
      const multiplying = normalising && k > 1 && s.motion < 0.5;
      const shown = multiplying ? before.map((v, i) => MathX.lerp(v, y[i], 2 * s.motion)) :
        normalising ? y.map((v, i) => MathX.lerp(v, x[i], k > 1 ? 2 * s.motion - 1 : s.motion)) : x;
      p.arrow(0, 0, ...shown, { color: C.blue, width: 3 });
      p.dot(...shown, { color: C.blue, r: 4 });
      p.text(multiplying ? 'multiplying' : normalising && s.motion < 1 ? 'normalising' : 'xₖ', ...shown, { color: C.blue, dx: 10, dy: 17 });
      if (s.mode !== 'bare') {
        const a = Math.atan2(x[1], x[0]);
        p.path(MathX.linspace(a, Math.PI / 4, 32).map(t => [0.45 * Math.cos(t), 0.45 * Math.sin(t)]), { color: C.teal, width: 2 });
        p.text('θₖ: angle to the yellow line', -1.05, -1.13, { color: C.teal, size: 12 });
      }
    },
    readouts: [
      { label: 'completed unit iterate k (normalisation target)', value: count, digits: 0 },
      { label: 'xₖ', value: s => '(' + vector(s, count(s)).map(v => Viz.fmt(v, 6)).join(', ') + ')' },
      { label: 'θₖ: angle to q₁, degrees', value: s => angle(vector(s, count(s))), digits: 4 },
      { label: 'θₖ / θₖ₋₁', value: ratio, digits: 6 },
      { label: 'ρₖ = xₖ·Axₖ (unit xₖ)', value: s => rho(vector(s, count(s))), digits: 6 },
      { label: '|λ₂ / λ₁|', value: () => 1 / 3, digits: 6 }
    ],
    steps: [
      { title: 'Which direction survives repeated multiplication?', see: 'The blue arrow is the lesson’s unit start x₀ = (1, 0); the grey circle marks length 1. The matrix A stays fixed throughout. Where will the arrow point after repeated multiplication and rescaling?',
        say: 'I multiply by the same matrix, then divide by the length.', enter(api) { enter(api, {}); } },
      { title: 'Multiply by A', see: 'The orange arrow grows from x₀ to y₁ = Ax₀ = (2, 1), whose length is √5. The yellow dashed line is q₁, the eigenline with eigenvalue 3; the grey dotted line is q₂, with eigenvalue 1. The teal arc measures the blue unit vector’s angle to q₁.',
        say: 'A times one, zero is two, one; multiplication turns the vector toward the top eigenline.',
        enter(api) { enter(api, { mode: 'multiply', motion: 0 }, true); } },
      { title: 'Divide by the length', see: 'The blue arrow shrinks along the orange product to x₁ = (2, 1)/√5 on the circle. During the shrink, readouts describe the completed unit result: θ₁ ≈ 18.4349 degrees and ρ₁ = 2.800000. Rescaling changes length but leaves direction fixed.',
        say: 'x one is two, one divided by the square root of five.',
        enter(api) { enter(api, { k: 1, mode: 'normalise', motion: 0 }, true); } },
      { title: 'Multiply and normalise again', see: 'The orange product now comes from x₁; the blue arrow turns and grows to that product, then shrinks to x₂ = (5, 4)/√41. Its angle is θ₂ ≈ 6.3402 degrees and its Rayleigh quotient is ρ₂ ≈ 2.975610. Readouts and the teal arc again describe the completed unit result.',
        say: 'the two coordinates become closer, and the Rayleigh quotient gets closer to three.',
        enter(api) { enter(api, { k: 2, mode: 'normalise', motion: 0 }, true); } },
      { title: 'The angle contracts', see: 'The blue result is x₃ = (14, 13)/√365, with θ₃ ≈ 2.1211 degrees and ρ₃ ≈ 2.997260. The ratio of consecutive angles is approaching |λ₂/λ₁| = 1/3. For this example, it is the tangent of the angle that is divided by exactly 3 at every step.',
        say: 'the tangent of the error angle is divided by three at each iteration.',
        enter(api) { enter(api, { k: 3, mode: 'normalise', motion: 0 }, true); } },
      { title: 'The lesson’s fourth iterate', see: 'The blue arrow reaches x₄ = (41, 40)/√3281, almost on the yellow line. Its angle is θ₄ ≈ 0.7073 degrees and ρ₄ ≈ 2.999695. Near the top eigenline the direction error contracts by about 1/3 per step; the Rayleigh quotient approaches 3.',
        say: 'the fourth unit vector points almost along the top eigenvector.',
        enter(api) { enter(api, { k: 4, mode: 'normalise', motion: 0 }, true); } },
      { title: 'A missing component never grows', see: 'The start is now at −45 degrees, along (1, −1), perpendicular to the yellow line. Even at k = 4, the blue arrow stays on the grey eigenline: θₖ = 90.0000 degrees and ρₖ = 1.000000. This page preserves that exact eigenline; rounding in other implementations is not a reliable rescue. Convergence to q₁ needs a nonzero starting component along it as well as |λ₁| > |λ₂|.',
        say: 'zero times any power of three stays zero, so the missing top component cannot grow.',
        enter(api) { enter(api, { start: -45, k: 4, mode: 'ready' }); } }
    ],
    controls: [
      { key: 'start', label: 'starting angle from the first axis (degrees)', min: -45, max: 45, step: 0.5, digits: 1, change: explore },
      { key: 'k', label: 'number of completed iterations k', min: 0, max: 8, step: 1, change: explore }
    ],
    predict: [
      { q: 'From x₀ = (1, 0), the first unit iterate is (2, 1)/√5. What is its Rayleigh quotient?', answer: 2.8, tol: 0.0005, digits: 6,
        explain: 'A(2, 1) = (5, 4), so ρ = (2 × 5 + 1 × 4)/(2² + 1²) = 14/5 = 2.8.',
        reveal(api) { enter(api, { k: 1, mode: 'normalise', motion: 0 }, true); } },
      { q: 'Starting along (1, −1), what Rayleigh quotient will you get after 4 iterations in exact arithmetic?', answer: 1, tol: 0.0005, digits: 6,
        explain: 'A(1, −1) = (1, −1). The direction never changes, so ρ = (1 + 1)/(1 + 1) = 1.',
        reveal(api) { enter(api, { start: -45, k: 4, mode: 'ready' }); } }
    ]
  });
})();
