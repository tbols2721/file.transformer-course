/* Lesson 075: conjugated length, exact backward error, and the normality premise. */
(function () {
  'use strict';
  const C = Viz.colors, cx = MathX.cx, sub = (z, w) => [z[0] - w[0], z[1] - w[1]];
  const complex = z => Viz.fmt(z[0], 4).replace('-', '−') + (z[1] < 0 ? ' − ' : ' + ') + Viz.fmt(Math.abs(z[1]), 4) + 'i';
  const base = { part: 'length', conjugate: false, re: 3, im: 4, nonnormal: false, a: 0.6, rhoRe: 1, rhoIm: 0, K: 3, disc: false };
  function data(s) {
    const rho = [s.rhoRe, s.rhoIm], a = MathX.clamp(s.a, 0, 1), k = MathX.clamp(s.K, 1, 99), den = Math.hypot(k, 1);
    const x = s.nonnormal ? [[k / den, 0], [1 / den, 0]] : [[a, 0], [0, Math.sqrt(Math.max(0, 1 - a * a))]];
    const Ax = s.nonnormal ? [[k / den, 0], [0, 0]] : [x[0], [0, 3 * x[1][1]]];
    const r = Ax.map((v, j) => sub(v, cx.mul(rho, x[j]))), norm = Math.hypot(cx.abs(r[0]), cx.abs(r[1]));
    const eig = s.nonnormal ? [0] : [1, 3], distance = Math.min(...eig.map(t => Math.hypot(t - rho[0], rho[1])));
    return { x, r, norm, distance, eig, rho };
  }
  function enter(api, values, target) { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 1800, 'inOut'); }
  Viz.page({
    view: { xmin: -5.5, xmax: 5.5, ymin: -4.5, ymax: 4.5, equal: true }, state: Object.assign({}, base),
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, X = t => b.xmin + w * t, Y = t => b.ymin + h * t;
      p.clear();
      if (s.part === 'length') {
        // Fit the complex-number plane to the current stage, with equal scales.
        const scale = Math.min(w * 0.72 / 8, h * 0.72 / 8), ox = X(0.45), oy = Y(0.5), at = z => [ox + scale * z[0], oy + scale * z[1]];
        p.line(...at([-4, 0]), ...at([4, 0]), { color: C.dim, width: 1 }); p.line(...at([0, -4]), ...at([0, 4]), { color: C.dim, width: 1 });
        p.text('Re', ...at([4, 0]), { dx: 9, color: C.dim }); p.text('Im', ...at([0, 4]), { dx: 9, color: C.dim });
        p.arrow(ox, oy, ...at([s.re, s.im]), { color: C.blue, width: 3 });
        p.text('z', ...at([s.re, s.im]), { color: C.blue, dx: 12, dy: -12 });
        if (s.conjugate) {
          p.arrow(ox, oy, ...at([s.re, -s.im]), { color: C.teal, dash: [5, 4], width: 2 });
          p.text('z̄', ...at([s.re, -s.im]), { color: C.teal, dx: 12, dy: 15 });
        }
        p.text(s.conjugate ? 'z̄z = |z|²; zz is a different product' : 'What makes a complex length positive?', X(0.5), Y(0.94), { align: 'center' });
        p.text('Real and imaginary coordinates use the same scale', X(0.5), Y(0.06), { align: 'center', color: C.dim, size: 12 });
        return;
      }
      if (s.part === 'cancel') {
        const x = t => X(0.18 + 0.28 * t);
        for (const y of [0.64, 0.30]) p.line(x(-0.2), Y(y), x(2.3), Y(y), { color: C.grid, width: 1 });
        p.arrow(x(0), Y(0.64), x(1), Y(0.64), { color: C.blue, width: 4 });
        p.arrow(x(1), Y(0.59), x(0), Y(0.59), { color: C.orange, width: 4 });
        p.dot(x(0), Y(0.59), { color: C.orange });
        p.arrow(x(0), Y(0.30), x(1), Y(0.30), { color: C.blue, width: 4 });
        p.arrow(x(1), Y(0.30), x(2), Y(0.30), { color: C.teal, width: 4 }); p.dot(x(2), Y(0.30), { color: C.teal });
        p.text('u = (1, i), a nonzero vector', X(0.5), Y(0.93), { align: 'center' });
        p.text('Wrong: 1² + i² = 1 − 1 = 0', X(0.5), Y(0.77), { align: 'center', color: C.orange });
        p.text('Right: |1|² + |i|² = 1 + 1 = 2', X(0.5), Y(0.43), { align: 'center', color: C.teal });
        p.text('A nonzero scalar cannot square to zero; vector terms can cancel.', X(0.5), Y(0.08), { align: 'center', color: C.dim, size: 12 });
        return;
      }
      const d = data(s), rad = s.disc ? d.norm : 0;
      const lo = Math.min(0, ...d.eig, d.rho[0] - rad), hi = Math.max(...d.eig, d.rho[0] + rad);
      const bot = Math.min(-0.15, d.rho[1] - rad), top = Math.max(0.15, d.rho[1] + rad);
      const scale = Math.min(0.77 * w / Math.max(1.2, hi - lo), 0.62 * h / Math.max(1, top - bot));
      const at = z => [X(0.5) + scale * (z[0] - (lo + hi) / 2), Y(0.52) + scale * (z[1] - (bot + top) / 2)];
      p.line(...at([lo, 0]), ...at([hi, 0]), { color: C.dim, width: 1 });
      if (s.disc && d.norm > 0) p.circle(...at(d.rho), scale * d.norm, { color: C.yellow, fill: C.yellow, fillAlpha: 0.08, width: 2 });
      d.eig.forEach(t => { p.dot(...at([t, 0]), { color: C.blue, r: 6 }); p.text('λ = ' + t, ...at([t, 0]), { color: C.blue, dy: 20, align: 'center' }); });
      // A small center marker keeps the true tiny disc visible at K = 99.
      p.dot(...at(d.rho), { color: C.orange, r: s.disc && d.norm < 0.03 ? 1.5 : 5 }); p.text('ρ', ...at(d.rho), { color: C.orange, dx: 10, dy: -14 });
      if (s.disc && d.norm > 0) p.line(...at(d.rho), ...at([d.rho[0], d.rho[1] + d.norm]), { color: C.yellow, width: 1 });
      p.text(s.nonnormal ? 'Aₖ = [[0, K], [0, 0]]: not normal' : 'A = diag(1, 3): normal', X(0.5), Y(0.94), { align: 'center' });
      p.text('Complex ρ-plane; equal scales, automatic zoom', X(0.5), Y(0.08), { align: 'center', color: C.dim, size: 12 });
      p.text('r = (' + complex(d.r[0]) + ', ' + complex(d.r[1]) + ')', X(0.5), Y(0.02), { align: 'center', size: 12 });
    },
    readouts: [
      { label: 'z² (not squared length)', value: s => s.part !== 'length' ? 'not shown' : complex(cx.mul([s.re, s.im], [s.re, s.im])) },
      { label: 'z̄z = |z|²', value: s => s.part !== 'length' ? 'not shown' : cx.mul([s.re, -s.im], [s.re, s.im])[0], digits: 4 },
      { label: 'uᵀu; u*u for u = (1, i)', value: s => s.part === 'cancel' ? '0; 2' : 'not shown' },
      { label: 'unit vector x', value: s => s.part !== 'residual' ? 'not shown' : data(s).x.map(complex).join('; ') },
      { label: '‖Ax − ρx‖; minimum unrestricted ‖E‖₂', value: s => s.part !== 'residual' ? 'not shown' : data(s).norm, digits: 6 },
      { label: 'dist(ρ, σ(A))', value: s => s.part !== 'residual' ? 'not shown' : data(s).distance, digits: 6 },
      { label: 'normal-distance theorem', value: s => s.part !== 'residual' ? 'not shown' : s.nonnormal ? 'inapplicable' : 'distance ≤ residual' }
    ],
    steps: [
      { title: 'Start with one complex number', see: 'The blue arrow is z = 3 + 4i. Its length is 5, so its squared length is 25. What multiplication produces that positive number?', say: 'The length is the distance to zero in the complex plane.', enter(api) { enter(api, {}); } },
      { title: 'Conjugate before multiplying', see: 'The dashed teal arrow is z̄ = 3 − 4i, the reflection of the blue arrow. The readouts compare z² = −7 + 24i with z̄z = 25. Only the conjugated product gives the squared length.', say: 'Conjugate z times z is the squared modulus of z.', enter(api) { enter(api, { conjugate: true }); } },
      { title: 'A vector can cancel its wrong squares', see: 'For u = (1, i), the upper row adds a blue step of 1 and an orange step of −1, returning to zero. The lower row replaces the second step by the teal squared modulus 1 and ends at 2. This is a vector cancellation; a nonzero complex scalar does not have square zero.', say: 'Use conjugation in each coordinate before adding squared lengths.', enter(api) { enter(api, { part: 'cancel', re: 0, im: 1, conjugate: true }); } },
      { title: 'Compute the residual in complex coordinates', see: 'Switch to the complex eigenvalue plane for the lesson’s normal matrix A = diag(1, 3), whose eigenvalues are the blue dots. Orange is the trial value ρ = 1, with unit vector x = (3/5, 4i/5). The displayed residual is r = (0, 8i/5), with length 1.6; its components belong to a vector, not to this scalar plane.', say: 'The residual is A x minus rho x, and its norm uses conjugation.', enter(api) { enter(api, { part: 'residual' }); } },
      { title: 'Two different conclusions', see: 'The yellow disc is centred at ρ and has radius ‖r‖. Since A is normal, at least one blue eigenvalue lies in the disc; moving ρ into the complex plane preserves that conclusion. For any matrix, E₀ = −r x* is a smallest unrestricted complex repair making (A + E₀)x = ρx; it need not preserve normality.', say: 'Backward error always holds; the nearby eigenvalue conclusion here requires normality.', enter(api) { enter(api, { part: 'residual', disc: true }, { rhoRe: 2, rhoIm: 0.5 }); } },
      { title: 'Remove the normality premise', see: 'Now A₃ = [[0, 3], [0, 0]], ρ = 1, and x = (3, 1)/√10. Its only eigenvalue is the blue dot at zero, distance 1 from orange. The yellow residual radius is 1/√10, so the disc contains no eigenvalue; the normal-distance theorem is inapplicable.', say: 'A nonnormal matrix can have a small residual far from every eigenvalue.', enter(api) { enter(api, { part: 'residual', nonnormal: true, disc: true }); } },
      { title: 'Make the residual tiny', see: 'Increase K from 3 to 99 while keeping ρ = 1 and x = (K, 1)/√(K² + 1). The yellow radius shrinks to 0.010100 at the displayed precision, but the blue eigenvalue stays at zero and its distance stays 1. The disc uses its true scale; it is not enlarged to make it visible.', say: 'The residual tends to zero while the eigenvalue distance stays one.', enter(api) { enter(api, { part: 'residual', nonnormal: true, disc: true }, { K: 99 }); } },
      { title: 'Keep the claim’s premise attached', see: 'Return to the normal matrix and move the trial vector to x = (1, 0), with ρ = 1. The yellow radius shrinks to zero at the blue eigenvalue. In symbols, dist(ρ, σ(A)) ≤ ‖Ax − ρx‖ for normal A and unit x; the unrestricted backward-error equality needs no normality premise.', say: 'State the vector normalization and the matrix class before interpreting a residual.', enter(api) { enter(api, { part: 'residual', disc: true }, { a: 1 }); } }
    ],
    controls: [
      { key: 're', label: 'real part of z', min: -3, max: 3, step: 0.1, change(api) { api.set({ part: 'length', conjugate: true }); } },
      { key: 'im', label: 'imaginary part of z', min: -4, max: 4, step: 0.1, change(api) { api.set({ part: 'length', conjugate: true }); } },
      { key: 'a', label: 'normal case: x = (a, i√(1 − a²))', min: 0, max: 1, step: 0.01, change(api) { api.set({ part: 'residual', nonnormal: false, disc: true }); } },
      { key: 'rhoRe', label: 'real part of trial ρ', min: 0, max: 3, step: 0.01, change(api) { api.set({ part: 'residual', disc: true }); } },
      { key: 'rhoIm', label: 'imaginary part of trial ρ', min: -1, max: 1, step: 0.01, change(api) { api.set({ part: 'residual', disc: true }); } },
      { key: 'nonnormal', label: 'use Aₖ and its vector xₖ', type: 'check', change(api) { api.set({ part: 'residual', disc: true }); } },
      { key: 'K', label: 'nonnormal case: K', min: 1, max: 99, step: 1, change(api) { api.set({ part: 'residual', nonnormal: true, disc: true }); } }
    ],
    predict: [
      { q: 'For the nonzero vector u = (1, i), what is its correct squared length?', answer: 2, tol: 0.001, digits: 0, explain: 'u*u = 1̄ × 1 + ī × i = 1 + 1 = 2. The unconjugated sum 1 + i² is zero.', reveal(api) { enter(api, { part: 'cancel', re: 0, im: 1, conjugate: true }); } },
      { q: 'For A₃, ρ = 1 and x = (3, 1)/√10, what is the squared residual norm?', answer: 0.1, tol: 0.001, digits: 3, explain: 'r = (0, −1)/√10, so ‖r‖² = 1/(3² + 1) = 1/10. The squared eigenvalue distance is 1.', reveal(api) { enter(api, { part: 'residual', nonnormal: true, disc: true }); } }
    ]
  });
})();
