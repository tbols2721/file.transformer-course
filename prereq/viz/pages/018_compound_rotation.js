/* Lesson 018: finite repeated products at theta = 1, using the lesson's table of n. */
(function () {
  'use strict';
  const C = Viz.colors, rows = [1, 2, 4, 16, 64, 256, 1024];
  const nOf = s => Math.max(1, Math.round(Number(s.n)));
  const path = s => MathX.cx.compoundPath(s.theta, nOf(s));
  const end = s => path(s)[nOf(s)];
  const target = s => MathX.cx.cis(s.theta);
  const distance = s => { const a = end(s), b = target(s); return Math.hypot(a[0] - b[0], a[1] - b[1]); };
  const reset = (api, n, layer) => api.set({ theta: 1, n, layer, ink: 1, preset: String(n) });

  Viz.page({
    view: { xmin: -1.35, xmax: 1.65, ymin: -1.3, ymax: 1.5, equal: true },
    state: { theta: 1, n: 1, layer: 0, ink: 1, preset: '1' },
    draw(p, s) {
      const n = nOf(s), pts = path(s), a = pts[n], b = target(s), dense = n > 60;
      p.clear().axes({ ticks: false, xlabel: 'Re', ylabel: 'Im' });
      p.circle(0, 0, 1, { color: C.blue, width: 2 });
      p.dot(0, 0, { color: C.dim, r: 3 });
      p.dot(1, 0, { color: C.teal, r: 4 });
      p.text('1', 1, 0, { color: C.teal, dx: 9, dy: 18 });
      if (s.layer >= 1) {
        for (let k = 0; k < n; k++) {
          const alpha = MathX.clamp(s.ink * n - k, 0, 1);
          if (alpha === 0) continue;
          p.path([[0, 0], pts[k], pts[k + 1]], { close: true, width: dense ? 0.25 : 0.8,
            color: C.dim, alpha: alpha * (dense ? 0.14 : 0.55), fill: C.teal, fillAlpha: alpha * 0.07 });
          p.line(...pts[k], ...pts[k + 1], { color: C.teal, width: dense ? 1 : 2, alpha });
          if (n <= 16) p.dot(...pts[k + 1], { color: C.teal, r: 2.5, alpha });
        }
        // Keep the complete product visible while its factors are inked in sequence.
        p.dot(...a, { color: C.yellow, r: 5 });
        p.text('Pₙ', ...a, { color: C.yellow, dx: 14, dy: -18 });
      }
      if (s.layer >= 2) {
        p.line(0, 0, ...b, { color: C.dim, width: 1, dash: [3, 4] });
        p.line(...a, ...b, { color: C.yellow, width: 2, dash: [3, 3] });
        // A hollow ring remains visible even when the finite product is within a pixel of the target.
        p.dot(...b, { color: C.orange, r: 9, ring: true });
        p.text('cis θ', ...b, { color: C.orange, align: 'right', dx: -16, dy: 18 });
      }
    },
    readouts: [
      { label: 'fixed θ (radians)', value: s => s.theta, digits: 6 },
      { label: 'factors n', value: s => String(nOf(s)) },
      { label: 'Pₙ = (1 + iθ/n)ⁿ (real, imaginary)', value: s => s.layer ? '(' + end(s).map(v => Viz.fmt(v, 6)).join(', ') + ')' : '—' },
      { label: '|Pₙ|', value: s => s.layer ? MathX.cx.abs(end(s)) : '—', digits: 6 },
      { label: 'arg Pₙ (radians)', value: s => s.layer ? MathX.cx.arg(end(s)) : '—', digits: 6 },
      { label: '|Pₙ − cis θ|', value: s => s.layer >= 2 ? distance(s) : '—', digits: 6 },
      { label: 'cis θ (real, imaginary)', value: s => s.layer >= 2 ? '(' + target(s).map(v => Viz.fmt(v, 6)).join(', ') + ')' : '—' }
    ],
    steps: [
      { title: 'Can small turn-and-stretch steps make a rotation?', see: 'The blue circle has radius 1, and the teal point starts at the number 1. The axes are the real and imaginary coordinates. For the lesson’s θ = 1, what happens if we multiply by 1 + iθ/n repeatedly, using n factors?',
        say: 'Start at one and multiply by one plus i theta over n, n times.',
        enter(api) { reset(api, 1, 0); } },
      { title: 'One factor leaves the circle', see: 'With n = 1, θ grows from 0 to 1 to draw the first teal triangle from 0 through 1 to the yellow endpoint Pₙ. At the end Pₙ = 1 + i, with modulus √2 and angle π/4. This factor stretches as well as turns, so its endpoint lies outside the blue unit circle.',
        say: 'One plus i has length square root of two, so it is not a pure rotation.',
        enter(api) { reset(api, 1, 1); api.set({ theta: 0 }); api.animate({ theta: 1 }, 1700, 'inOut'); } },
      { title: 'Two similar triangles', see: 'Now keep θ = 1 fixed and use n = 2. The teal chain joins 1, 1 + i/2, and the yellow endpoint P₂ = 3/4 + i; its triangles share the origin and have the same shape. They appear in multiplication order while the complete endpoint stays marked. The modulus is 5/4, still greater than 1.',
        say: 'Two factors give three quarters plus i, whose length is five quarters.',
        enter(api) { reset(api, 2, 1); api.set({ ink: 0 }); api.animate({ ink: 1 }, 2000, 'inOut'); } },
      { title: 'Compare four factors with the target', see: 'With θ = 1 and n = 4, the teal chain ends at the yellow point P₄. The new orange ring marks the exact target cis θ = cos θ + i sin θ; its grey radius has length 1. The yellow dashed segment measures the remaining distance, so a finite product is still distinguishable from the target.',
        say: 'The finite product and the unit-circle target are different points.',
        enter(api) { reset(api, 4, 2); api.set({ ink: 0 }); api.animate({ ink: 1 }, 2200, 'inOut'); } },
      { title: 'Smaller increments reduce the stretch', see: 'Keep θ = 1 and the orange target fixed while n grows from 4 to 16. Each teal triangle is thinner, and the chain stays closer to the blue circle. Its final modulus is (1 + θ²/n²) raised to n/2; it remains greater than 1 at every finite n shown.',
        say: 'Smaller increments reduce the total stretch.',
        enter(api) { reset(api, 4, 2); api.set({ preset: 'custom' }); api.animate({ n: 16 }, 2200, 'inOut'); } },
      { title: 'The end angle also approaches theta', see: 'Now n grows from 16 to 64, with θ = 1 unchanged. The yellow endpoint moves toward the orange target in both length and angle. For this θ, arg Pₙ = n arctan(1/n), which is below 1 radian; check its read-out as the increments shrink.',
        say: 'The length approaches one and the angle approaches one radian.',
        enter(api) { reset(api, 16, 2); api.set({ preset: 'custom' }); api.animate({ n: 64 }, 2400, 'inOut'); } },
      { title: 'The limit has the exponential name', see: 'Increase n from 64 to 1024 while θ stays 1; the yellow endpoint and orange ring nearly coincide, but the distance read-out stays positive even when the angle rounds to θ. The modulus approaches 1 and the endpoint approaches cos θ + i sin θ. The lesson names this limit e^(iθ) = cis θ; these finite pictures are numerical evidence, not a proof of the limit. Use the table selector to revisit n = 1, 2, 4, 16, 64, 256, 1024.',
        say: 'E to the i theta is cosine theta plus i sine theta.',
        enter(api) { reset(api, 64, 2); api.set({ preset: 'custom' }); api.animate({ n: 1024 }, 3200, 'inOut'); } }
    ],
    controls: [
      { key: 'n', label: 'number of factors n (θ stays 1)', min: 1, max: 1024, step: 1, digits: 0,
        change(api) { api.set({ theta: 1, layer: 2, ink: 1, preset: 'custom' }); } },
      { key: 'preset', label: 'rows of the lesson’s table', type: 'choice', options: [['custom', 'slider value'], ...rows.map(n => [String(n), 'n = ' + n])],
        change(api) { const chosen = api.state.preset; api.set({ theta: 1, layer: 2, ink: 1, n: chosen === 'custom' ? Number(api.state.n) : Number(chosen) }); } }
    ],
    predict: [
      { q: 'For θ = 1 and n = 2, what is the real part of (1 + i/2)²?', answer: 0.75, tol: 0.005, digits: 2,
        explain: '(1 + i/2)² = 1 + i + i²/4 = 1 + i − 1/4 = 3/4 + i. Its real part is 3/4 = 0.75.',
        reveal(api) { reset(api, 2, 2); } },
      { q: 'For θ = 1 and n = 2, what is the modulus of (1 + i/2)²?', answer: 1.25, tol: 0.005, digits: 2,
        explain: '|3/4 + i|² = 9/16 + 1 = 25/16. Taking the positive square root gives 5/4 = 1.25, greater than 1.',
        reveal(api) { reset(api, 2, 2); } }
    ]
  });
})();
