/* Lesson 018: the worked product 2 cis(pi/6) times 3 cis(pi/3), then powers of i. */
(function () {
  'use strict';
  const C = Viz.colors, PI = Math.PI;
  const z = s => MathX.cx.cis(s.alpha).map(v => s.r * v);
  const w = s => MathX.cx.cis(s.beta).map(v => s.length * v);
  const product = s => MathX.cx.mul(z(s), w(s));
  const arg = v => { const a = MathX.cx.arg(v); return a <= -PI + 1e-12 ? PI : a; };
  const reset = (api, layer, length, beta) => api.set({ r: 2, alpha: PI / 6, length, beta, layer });

  Viz.page({
    view: { xmin: -7.4, xmax: 7.4, ymin: -7.4, ymax: 7.4, equal: true },
    state: { r: 2, alpha: PI / 6, length: 3, beta: PI / 3, layer: 0 },
    draw(p, s) {
      const a = z(s), b = w(s), c = product(s), together = Math.hypot(a[0] - c[0], a[1] - c[1]) < 0.25;
      p.clear().axes({ ticks: false, xlabel: 'Re', ylabel: 'Im' });
      if (s.layer === 3) p.circle(0, 0, s.r, { color: C.dim, width: 1, dash: [4, 4] });
      if (s.layer >= 1) {
        p.path([[0, 0], [1, 0], b], { close: true, color: C.teal, width: 1.5, fill: C.teal, fillAlpha: 0.13 });
        p.arrow(0, 0, ...b, { color: C.teal, width: 4 });
        p.dot(1, 0, { color: C.dim, r: 3 });
        p.text('1', 1, 0, { color: C.dim, dx: 6, dy: 19, size: 12 });
        p.text('w', ...b, { color: C.teal, dx: b[0] < 0 ? -12 : 12, align: b[0] < 0 ? 'right' : 'left', dy: -17 });
      }
      if (s.layer >= 2) {
        p.path([[0, 0], a, c], { close: true, color: C.yellow, width: 1.5, fill: C.yellow, fillAlpha: 0.08 });
        if (s.layer === 3) p.path(MathX.linspace(s.alpha, s.alpha + s.beta, 160).map(t => MathX.cx.cis(t).map(v => s.r * v)), { color: C.yellow, width: 1, alpha: 0.5 });
        p.arrow(0, 0, ...c, { color: C.yellow, width: 3 });
        p.dot(...c, { color: C.yellow, ring: together, r: together ? 8 : 5 });
        if (!together) p.text('zw', ...c, { color: C.yellow, dx: c[0] < -0.1 ? -12 : 12, align: c[0] < -0.1 ? 'right' : 'left', dy: -9 });
      }
      p.arrow(0, 0, ...a, { color: C.blue, width: 2 });
      p.dot(...a, { color: C.blue, r: 4 });
      const coincident = Math.hypot(a[0] - c[0], a[1] - c[1]) < 1e-10;
      p.text(together && s.layer >= 2 ? (coincident ? 'z = zw' : 'z, zw') : 'z', ...a, { color: C.blue, dx: 12, dy: 18 });
      p.dot(0, 0, { color: C.dim, r: 3 });
    },
    readouts: [
      { label: '|z|', value: s => MathX.cx.abs(z(s)), digits: 6 },
      { label: '|w|', value: s => MathX.cx.abs(w(s)), digits: 6 },
      { label: '|zw| = |z||w|', value: s => s.layer >= 2 ? MathX.cx.abs(product(s)) : '—', digits: 6 },
      { label: 'arg z (radians)', value: s => arg(z(s)), digits: 6 },
      { label: 'arg w (principal, radians)', value: s => arg(w(s)), digits: 6 },
      { label: 'arg zw (principal, radians)', value: s => s.layer >= 2 ? arg(product(s)) : '—', digits: 6 },
      { label: 'α + β (turns kept, radians)', value: s => s.layer >= 2 ? s.alpha + s.beta : '—', digits: 6 },
      { label: 'zw (real, imaginary)', value: s => s.layer >= 2 ? '(' + product(s).map(v => Viz.fmt(v, 6)).join(', ') + ')' : '—' }
    ],
    steps: [
      { title: 'What does multiplication do to an arrow?', see: 'The blue arrow is z = 2 cis(π/6) = √3 + i in the complex plane. It has length 2 and angle π/6; the horizontal axis is real and the vertical axis is imaginary. How will multiplying by w change its length and direction?',
        say: 'Z has length two and angle pi over six.',
        enter(api) { reset(api, 0, 3, PI / 3); } },
      { title: 'Draw the multiplier’s triangle', see: 'The teal arrow is w = 3 cis(π/3), with length 3 and angle π/3. The teal triangle joins 0, the grey point 1, and w. Keep this triangle in view: multiplication by z will send its vertices to 0, z, and zw.',
        say: 'W has length three and angle pi over three.',
        enter(api) { reset(api, 1, 3, PI / 3); } },
      { title: 'Multiply lengths and add angles', see: 'The yellow triangle joins 0, z, and the product zw; it is the teal triangle turned by π/6 and enlarged by 2. Its long yellow arrow ends at 6i: lengths give 2 × 3 = 6, and angles give π/6 + π/3 = π/2. Equivalently, multiplying the blue z by w turns it through π/3 and scales it by 3.',
        say: 'The product has length six and angle pi over two, so it is six i.',
        enter(api) { reset(api, 2, 3, PI / 3); } },
      { title: 'An added angle need not be principal', see: 'Keep blue z fixed and turn teal w from π/3 to π, with its length fixed at 3. At the end the added angle is 7π/6, while the yellow product’s principal angle is −5π/6. They differ by 2π and name the same ray; principal angles need not add without adjustment.',
        say: 'The angles add, but the principal angle can differ by a full turn.',
        enter(api) { reset(api, 2, 3, PI / 3); api.animate({ beta: PI }, 2500, 'inOut'); } },
      { title: 'Multiply by i: one quarter turn', see: 'The multiplier now has length 1 and turns from 1 to i. At the end the yellow arrow is iz, a quarter turn beyond blue z; the grey circle marks their fixed distance 2 from the origin. Multiplication by i turns without stretching.',
        say: 'Multiplying by i adds one quarter turn and keeps the length.',
        enter(api) { reset(api, 3, 1, 0); api.animate({ beta: PI / 2 }, 1600, 'inOut'); } },
      { title: 'Multiply by i again', see: 'The teal accumulated multiplier turns from i to i² = −1. The yellow product ends opposite blue z: i²z = −z. Two quarter turns make a half turn, while the length stays 2.',
        say: 'I squared is minus one because two quarter turns make a half turn.',
        enter(api) { reset(api, 3, 1, PI / 2); api.animate({ beta: PI }, 1600, 'inOut'); } },
      { title: 'Complete the cycle', see: 'Two more quarter turns carry the teal multiplier through −i and back to 1. The yellow product passes through −iz and returns to z, where its yellow ring surrounds the blue tip. Four multiplications by i give i⁴ = 1.',
        say: 'Four quarter turns return the arrow to its starting point.',
        enter(api) { reset(api, 3, 1, PI); api.animate({ beta: 2 * PI }, 2800, 'inOut'); } },
      { title: 'Return to the lesson’s product', see: 'The worked example is restored: the blue z and teal w give the yellow product 6i. For nonzero factors, |zw| = |z||w| and an angle of zw is the sum of their angles. Try the length and angle sliders; when a triangle becomes a straight line, the same multiplication rule still holds.',
        say: 'Multiply the lengths and add the angles.',
        enter(api) { reset(api, 2, 3, PI / 3); } }
    ],
    controls: [
      { key: 'length', label: 'length |w| (nonzero)', min: 0.5, max: 3, step: 0.01, digits: 2, change(api) { api.set({ layer: 2 }); } },
      { key: 'beta', label: 'angle β of w (radians, turns kept)', min: -PI, max: 2 * PI, step: 0.001, digits: 6, change(api) { api.set({ layer: 2 }); } }
    ],
    predict: [
      { q: 'For z = 2 cis(π/6) and w = 3 cis(π/3), what is |zw|?', answer: 6, tol: 0.005, digits: 0,
        explain: '|zw| = |z||w| = 2 × 3 = 6. The angle does not change the length.', reveal(api) { reset(api, 2, 3, PI / 3); } },
      { q: 'Multiply i by i. What is the real part of the result?', answer: -1, tol: 0.005, digits: 0,
        explain: 'i × i = i² = −1. The angle calculation gives π/2 + π/2 = π, whose unit-circle point is (−1, 0).',
        reveal(api) { api.set({ r: 1, alpha: PI / 2, length: 1, beta: PI / 2, layer: 2 }); } }
    ]
  });
})();
