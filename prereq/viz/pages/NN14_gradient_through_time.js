/* NN14: scalar states and the product along a single temporal route. */
(function () {
  'use strict';
  const C = Viz.colors, integer = (v, lo, hi) => MathX.clamp(Math.round(v), lo, hi);
  const initial = { T: 1, w: 0.5, drive: 1, activation: 'identity', back: 0, reverse: false };
  function run(s) {
    const T = integer(s.T, 1, 50), x = s.activation === 'identity' ? [1, 2, 0] : [1, 0.5, -1];
    const h = [0], factors = [1], logs = Array(T + 1).fill(0);
    for (let t = 1; t <= T; t++) {
      const z = s.drive * x[(t - 1) % 3] + s.w * h[t - 1];
      h.push(s.activation === 'identity' ? z : Math.tanh(z));
      factors.push(s.w * (s.activation === 'identity' ? 1 : 1 - h[t] * h[t]));
    }
    for (let t = T - 1; t >= 0; t--) logs[t] = logs[t + 1] + Math.log10(factors[t + 1]);
    return { T, x, h, factors, logs, gradient: logs.map(v => 10 ** v) };
  }
  function start(api, values, target) { api.set(Object.assign({}, initial, values)); if (target) api.animate(target, 2400, 'inOut'); }
  const fmt = x => Viz.fmt(x, 4).replace(/-/g, '−');
  const power = n => '10' + String(n).split('').map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('');
  const active = api => api.set({ reverse: true, back: 50 });
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: initial,
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin, d = run(s);
      const xx = x => b.xmin + x * W, yy = y => b.ymin + y * H, at = t => 0.14 + 0.77 * t / d.T;
      const text = (v, x, y, color = C.text, size = 13, align = 'center') => p.text(v, xx(x), yy(y), { color, size, align });
      const box = (x, y, w, h, color) => p.rect(xx(x), yy(y), w * W, h * H, { color, fill: color, fillAlpha: 0.22, width: d.T > 12 ? 0.6 : 1.2 });
      const maxH = Math.max(1, ...d.h.map(Math.abs)), bw = Math.min(0.055, 0.40 / (d.T + 1));
      text('hₜ = ' + (s.activation === 'identity' ? 'xₜ + wₕhₜ₋₁' : 'tanh(xₜ + wₕhₜ₋₁)') + '; wₓ = 1, b = 0', 0.5, 0.96, C.blue);
      for (let t = 0; t <= d.T; t++) {
        if (t > 0) p.arrow(xx(at(t - 1) + bw / 2), yy(0.87), xx(at(t) - bw / 2), yy(0.87), { color: C.orange, width: d.T > 12 ? 0.6 : 1.5, head: 6 });
        box(at(t) - bw / 2, 0.84, bw, 0.06, C.blue);
        if (d.T <= 6) text('h' + t, at(t), 0.87, C.blue, 12);
        box(at(t) - bw / 2, 0.66, bw, 0.14 * d.h[t] / maxH, C.blue);
      }
      p.line(xx(0.06), yy(0.66), xx(0.94), yy(0.66), { color: C.dim, width: 1 });
      text('blue bars: hₜ; full height = ' + (maxH >= 100 ? maxH.toExponential(1) : fmt(maxH)), 0.5, 0.49, C.dim, 12);
      if (!s.reverse) return;
      const back = integer(s.back, 0, d.T), first = d.T - back;
      const lo = Math.min(-1, Math.floor(Math.min(...d.logs))), hi = Math.max(0, Math.ceil(Math.max(...d.logs)));
      const gy = v => 0.15 + 0.24 * (v - lo) / (hi - lo);
      [lo, 0, hi].filter((v, i, a) => a.indexOf(v) === i).forEach(v => {
        p.line(xx(0.14), yy(gy(v)), xx(0.91), yy(gy(v)), { color: C.grid, width: 1 });
        text(power(v), 0.12, gy(v), C.dim, 11, 'right');
      });
      p.line(xx(0.14), yy(0.15), xx(0.14), yy(0.39), { color: C.dim, width: 1 });
      const points = d.logs.slice(first).map((v, i) => [xx(at(first + i)), yy(gy(v))]);
      p.path(points, { color: C.yellow, width: 2 });
      points.forEach(v => p.dot(v[0], v[1], { color: C.yellow, r: d.T > 12 ? 2 : 4 }));
      for (let t = d.T; t > first; t--) p.arrow(xx(at(t)), yy(0.45), xx(at(t - 1)), yy(0.45), { color: C.yellow, width: 1, head: 5 });
      text('∂hT/∂hₖ: yellow products, logarithmic vertical axis', 0.5, 0.075, C.yellow, 12);
      text('k = 0', 0.14, 0.115, C.dim, 11); text('k = T = ' + d.T, 0.91, 0.115, C.dim, 11);
    },
    readouts: [
      { label: 'T; wₕ; input multiplier', value: s => integer(s.T, 1, 50) + '; ' + Viz.fmt(s.w, 2) + '; ' + Viz.fmt(s.drive, 2) },
      { label: 'xₜ (repeat this pattern after step 3)', value: s => run(s).x.map(v => fmt(v * s.drive)).join(', ') },
      { label: 'h₁, h₂, h₃ (when present)', value: s => run(s).h.slice(1, 4).map(fmt).join(', ') },
      { label: 'local factors wₕ × slope (first steps)', value: s => run(s).factors.slice(1, 4).map(fmt).join(', ') },
      { label: '∂hT/∂h₀ (one route, not the multi-loss adjoint)', value: s => run(s).gradient[0].toExponential(6) },
      { label: 'bar range −max|h| to +max|h| (at least ±1)', value: s => Math.max(1, ...run(s).h.map(Math.abs)).toExponential(3) }
    ],
    steps: [
      { title: 'What carries an earlier change forward?', see: 'Blue boxes are scalar hidden states; the orange link reuses wₕ. The blue bar is the new state after the first input, with h₀ = 0, wₓ = 1 and b = 0. For the identity cell, input 1 gives h₁ = 1; how much will later states feel a change here?', say: 'the same recurrent weight carries the state from one time to the next.', enter(api) { start(api, {}); } },
      { title: 'Unroll the lesson’s three-step example', see: 'The chain grows to three steps with inputs (1, 2, 0) and wₕ = 0.5. The blue states are 1, 2.5, 1.25; the bar scale printed below them adjusts to the largest state. Each new state uses the old state and the next input.', say: 'one, then two point five, then one point two five: the state is carried forward.', enter(api) { start(api, {}, { T: 3 }); } },
      { title: 'Send a derivative back along the chain', see: 'The yellow points show ∂hT/∂hₖ, starting at 1 on the right and moving left. Each identity step multiplies by 0.5, so the derivatives at h₂, h₁, h₀ are 0.5, 0.25, 0.125. Equal vertical distances on this logarithmic axis mean equal ratios, not equal differences.', say: 'three factors of one half give one eighth at the initial state.', enter(api) { start(api, { T: 3, reverse: true }, { back: 3 }); } },
      { title: 'Tanh contributes another local factor', see: 'Now use the lesson’s tanh inputs (1, 0.5, −1); blue states round to 0.7616, 0.7068, −0.5694. Each yellow step multiplies by wₕ times the tanh slope, which is 1 − hₜ². This plot follows only the last-state derivative; the lesson’s objective h₂ + 2h₃ adds two seeded routes.', say: 'the temporal derivative is the product of recurrent weights and local activation slopes.', enter(api) { start(api, { T: 3, activation: 'tanh', reverse: true }, { back: 3 }); } },
      { title: 'At zero state, small factors shrink geometrically', see: 'The input multiplier is zero, so every blue state stays zero and every tanh slope is 1. With wₕ = 0.9, lengthening the chain to 50 steps multiplies the initial-state derivative by 0.9 at every link. The yellow points form a straight line on the log axis.', say: 'at zero state, the derivative is the recurrent weight raised to the number of steps.', enter(api) { start(api, { T: 3, w: 0.9, drive: 0, activation: 'tanh', reverse: true, back: 50 }, { T: 50 }); } },
      { title: 'The same zero states can have growing sensitivity', see: 'Keep all inputs zero and raise wₕ to 1.1. The blue states remain zero, but the yellow derivative now grows toward earlier states because every local factor exceeds 1. This is growth of sensitivity, even though the forward state has not moved.', say: 'a zero forward state can still have an exploding temporal derivative.', enter(api) { start(api, { T: 50, w: 0.9, drive: 0, activation: 'tanh', reverse: true, back: 50 }, { w: 1.1 }); } },
      { title: 'Large weights do not force a large product', see: 'Keep wₕ = 1.1 and turn on the inputs, repeating (1, 0.5, −1) along the chain. Blue states move away from zero, reducing the tanh slopes. The derivative shrinks overall toward the start, although some local factors exceed 1. Here ∂hT/∂hₖ equals the product of wₕ(1 − hₜ²) along that route.', say: 'the full product determines sensitivity; the recurrent weight alone does not.', enter(api) { start(api, { T: 50, w: 1.1, drive: 0, activation: 'tanh', reverse: true, back: 50 }, { drive: 1 }); } }
    ],
    controls: [
      { key: 'T', label: 'sequence length T', min: 1, max: 50, step: 1, change: active },
      { key: 'w', label: 'recurrent weight wₕ', min: 0.1, max: 1.5, step: 0.05, digits: 2, change: active },
      { key: 'drive', label: 'input multiplier', min: 0, max: 3, step: 0.05, digits: 2, change: active },
      { key: 'activation', label: 'cell and input pattern', type: 'choice', options: [['identity', 'identity: (1, 2, 0)'], ['tanh', 'tanh: (1, 0.5, −1)']], change: active }
    ],
    predict: [
      { q: 'Identity cell: h₀ = 0, wₓ = 1, wₕ = 0.5, b = 0 and inputs (1,2,0). What is h₃?', answer: 1.25, tol: 0.005, digits: 2, explain: 'h₁ = 1 and h₂ = 2 + 0.5×1 = 2.5. Then h₃ = 0 + 0.5×2.5 = 1.25.', reveal(api) { start(api, { T: 3 }); } },
      { q: 'For the same identity cell over three steps, what is ∂h₃/∂h₀?', answer: 0.125, tol: 0.0005, digits: 3, explain: 'The three local derivatives are all 0.5. Their product is 0.5×0.5×0.5 = 0.125.', reveal(api) { start(api, { T: 3, reverse: true, back: 3 }); } }
    ]
  });
})();
