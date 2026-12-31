/* DOC02: the lesson's bowl and rates; switch only Adam's bias correction. */
(function () {
  'use strict';
  const C = Viz.colors, N = 100, start = [-4, 1.5], f = (x, y) => 0.5 * (x * x + 25 * y * y), grad = (x, y) => [x, 25 * y];
  const index = s => MathX.clamp(Math.round(s.t), 0, N);
  const gd = MathX.gradientDescent(grad, start, 0.075, N);
  function momentum() {
    const out = [start.slice()]; let p = start.slice(), vel = [0, 0];
    for (let t = 1; t <= N; t++) { const g = grad(...p); vel = vel.map((v, j) => 0.9 * v + g[j]); p = p.map((v, j) => v - 0.02 * vel[j]); out.push(p); }
    return out;
  }
  function adam(corrected) {
    let p = start.slice(), m = [0, 0], v = [0, 0];
    const out = [{ p: p.slice(), g: null, m: m.slice(), v: v.slice(), mh: null, vh: null, delta: null }];
    for (let t = 1; t <= N; t++) {
      const g = grad(...p);
      m = m.map((a, j) => 0.9 * a + (1 - 0.9) * g[j]); v = v.map((a, j) => 0.999 * a + (1 - 0.999) * g[j] ** 2);
      const mh = m.map(a => a / (1 - 0.9 ** t)), vh = v.map(a => a / (1 - 0.999 ** t));
      const delta = (corrected ? mh : m).map((a, j) => 0.2 * a / (Math.sqrt((corrected ? vh : v)[j]) + 1e-8));
      p = p.map((a, j) => a - delta[j]); out.push({ p, g, m, v, mh, vh, delta });
    }
    return out;
  }
  const mom = momentum(), adamRuns = [adam(false), adam(true)];
  const rows = s => adamRuns[s.corrected ? 1 : 0], row = s => rows(s)[index(s)];
  const pair = a => a === null ? '—' : a.map(x => Viz.fmt(x, 6)).join(', ');
  const moment = (key, s) => pair(row(s)[key]);
  Viz.page({
    view: { xmin: -4.6, xmax: 2.6, ymin: -1.9, ymax: 2.0, equal: true, margin: 0 },
    state: { t: 0, corrected: true, layer: 0 },
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin, X = u => b.xmin + W * u, Y = v => b.ymin + H * v;
      const t = MathX.clamp(Math.round(s.t), 0, rows(s).length - 1);
      p.line(X(0.07), 0, X(0.93), 0, { color: C.grid, width: 1 }); p.line(0, Y(0.12), 0, Y(0.82), { color: C.grid, width: 1 });
      [1, 5, 15, 30, 50].forEach(level => p.segments(MathX.contourSegments(f, level, X(0.06), X(0.94), Y(0.13), Y(0.82), 70), { color: C.blue, width: 0.8, alpha: 0.5 }));
      p.dot(0, 0, { color: C.dim, r: 4 }); if (s.layer === 0) p.text('minimum (0, 0)', 0, 0, { color: C.dim, dx: 10, dy: 20, size: 12 });
      p.dot(...start, { color: C.white, r: 5 }); p.text('start (−4, 1.5)', ...start, { color: C.dim, dx: 8, dy: -16, size: 12 });
      const lines = [{ path: gd, color: C.teal, name: 'GD', level: 1 }, { path: mom, color: C.orange, name: 'momentum', level: 2 }, { path: rows(s).map(r => r.p), color: C.purple, name: 'Adam', level: 3 }];
      lines.forEach((line, j) => {
        if (s.layer < line.level) return;
        p.path(line.path.slice(0, t + 1), { color: line.color, width: 1.6 });
        p.dot(...line.path[t], { color: line.color, r: 5, ring: j === 2 });
        p.text(line.name, X(0.40 + j * 0.17), Y(0.93), { color: line.color, align: 'center', size: 13 });
      });
      if (s.layer >= 3 && t > 0 && t <= 5) p.arrow(...rows(s)[t - 1].p, ...row(s).p, { color: C.yellow, width: 3 });
      p.text('f = ½(x² + 25y²) · x and y use equal scales', X(0.5), Y(0.06), { align: 'center', color: C.dim, size: 12 });
      p.text('y', 0, Y(0.84), { color: C.dim, dx: 8 }); p.text('x', X(0.94), 0, { color: C.dim, dy: -12 });
    },
    readouts: [
      { label: 'completed steps t', value: s => index(s), digits: 0 },
      { label: 'f (GD)', value: s => f(...gd[index(s)]), digits: 6 },
      { label: 'f (momentum)', value: s => f(...mom[index(s)]), digits: 6 },
      { label: 'f (Adam)', value: s => f(...row(s).p), digits: 6 },
      { label: 'Adam gₜ (x, y)', value: s => moment('g', s) },
      { label: 'mₜ (x, y)', value: s => moment('m', s) },
      { label: 'vₜ (x, y)', value: s => moment('v', s) },
      { label: 'm̂ₜ (x, y)', value: s => moment('mh', s) },
      { label: 'v̂ₜ (x, y)', value: s => moment('vh', s) },
      { label: 'Δₜ (x, y)', value: s => moment('delta', s) },
      { label: 'Adam θₜ (x, y)', value: s => pair(row(s).p) },
      { label: 'Adam uses', value: s => s.corrected ? 'm̂ₜ, v̂ₜ · correction on' : 'mₜ, vₜ · correction off' }
    ],
    steps: [
      { title: 'Same bowl, same start: what changes?', see: 'The blue level curves belong to f(x,y) = ½(x² + 25y²). All methods start at the white point (−4,1.5), with loss 36.125000; the minimum is the grey point. How will the steep y direction change their paths?', say: 'The same starting point has a much steeper gradient in the y direction.', enter(api) { api.set({ t: 0, corrected: true, layer: 0 }); } },
      { title: 'Gradient descent flips across the valley', see: 'The teal path is gradient descent with η = 0.075. Each step multiplies x by 0.925 and y by −0.875, so y changes sign while x approaches the minimum slowly. Both factors have magnitude below one, so this quadratic run converges.', say: 'The steep direction sets the stable step size, and the shallow direction moves slowly.', enter(api) { api.set({ t: 0, corrected: true, layer: 1 }); api.animate({ t: 10 }, 2400, 'inOut'); } },
      { title: 'Momentum carries motion across the minimum', see: 'Orange adds heavy-ball momentum with η = 0.02 and β = 0.9, starting with zero velocity. The new velocity is β times the old velocity plus the current gradient. Its path swings because the stored velocity can keep pointing across the valley.', say: 'Momentum remembers earlier gradients and can carry the point past the minimum.', enter(api) { api.set({ t: 0, corrected: true, layer: 2 }); api.animate({ t: 30 }, 3000, 'inOut'); } },
      { title: 'Adam divides by a coordinate’s gradient scale', see: 'Purple adds Adam with α = 0.2, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. The yellow arrow is its first displacement; the moment readouts below show x then y, and Δₜ is the signed quantity subtracted from θₜ₋₁. Bias correction makes m̂₁ = g₁ and v̂₁ = g₁², so the first coordinate step magnitudes are nearly equal.', say: 'Adam scales each coordinate using its own moving average of squared gradients.', enter(api) { api.set({ t: 0, corrected: true, layer: 3 }); api.animate({ t: 1 }, 1000, 'inOut'); } },
      { title: 'Switch off the bias correction', see: 'Replay the first step with the raw moments in the update. The purple displacement is larger because the zero-start shrinkage differs for m and v. The hats remain visible for comparison, but the update uses m and v while the switch is off; this replays the whole Adam path from the same start.', say: 'Without correction the two moment shrinkages do not cancel in the update ratio.', enter(api) { api.set({ t: 0, corrected: false, layer: 3 }); api.animate({ t: 1 }, 1000, 'inOut'); } },
      { title: 'Follow the changing gradients', see: 'Restore bias correction and advance all paths together through 30 steps. The purple path bends as its gradient history changes; a corrected average need not equal the latest gradient. Correcting initialization bias does not make a changing gradient distribution stationary.', say: 'Bias correction removes the known zero-start weight, not the effect of changing gradients.', enter(api) { api.set({ t: 0, corrected: true, layer: 3 }); api.animate({ t: 30 }, 3200, 'inOut'); } },
      { title: 'Compare losses without declaring a winner', see: 'Continue to step 100 and compare the losses below the plot. For this bowl and these rates, gradient descent ends with the lowest loss; earlier steps give other rankings. Adam uses Δₜ = αm̂ₜ/(√v̂ₜ + ε), but this single run with unequal rates cannot establish optimizer dominance.', say: 'The update equations explain the paths; a single bowl does not rank optimizers in general.', enter(api) { api.set({ t: 30, corrected: true, layer: 3 }); api.animate({ t: 100 }, 3600, 'inOut'); } }
    ],
    controls: [
      { key: 't', label: 'steps completed by every method', min: 0, max: N, step: 1, change(api) { api.set({ layer: 3 }); } },
      { key: 'corrected', label: 'Adam bias correction (replay from start)', type: 'check', change(api) { api.set({ layer: 3 }); } }
    ],
    predict: [
      { q: 'Start at y = 1.5. With gradient 25y and GD rate 0.075, what is y after one step?', answer: -1.3125, tol: 0.000001, digits: 6, explain: '1.5 − 0.075 × (25 × 1.5) = 1.5 − 2.8125 = −1.312500. The sign changes.', reveal(api) { api.set({ t: 1, corrected: true, layer: 3 }); } },
      { q: 'At the first Adam step, x = −4 and m₀ = 0. With β₁ = 0.9, what is the raw first moment m₁ in the x coordinate?', answer: -0.4, tol: 0.000001, digits: 6, explain: 'm₁ = 0.9 × 0 + 0.1 × (−4) = −0.400000. Dividing by 1 − 0.9 gives m̂₁ = −4.', reveal(api) { api.set({ t: 1, corrected: false, layer: 3 }); } }
    ]
  });
})();
