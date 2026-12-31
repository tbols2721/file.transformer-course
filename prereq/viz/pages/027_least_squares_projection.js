/* Lesson 027: the line fit, seen in output space. All three coordinates use the same scale. */
(function () {
  'use strict';
  const C = Viz.colors, y = [1, 2, 2], a1 = [1, 1, 1], a2 = [0, 1, 2];
  const fitted = s => [s.alpha, s.alpha + s.beta, s.alpha + 2 * s.beta];
  const residual = s => fitted(s).map((v, i) => y[i] - v);
  const dot = (u, v) => u.reduce((sum, x, i) => sum + x * v[i], 0);
  const loss = s => dot(residual(s), residual(s));
  const xyz = v => '(' + v.map(x => Viz.fmt(x, 3)).join(', ') + ')';
  const base = { alpha: 1, beta: 0, plane: false, target: false, candidate: false, residual: false, normal: false };
  const enter = (api, values, end) => { api.set(Object.assign({}, base, values)); if (end) api.animate(end, 1800, 'inOut'); };
  let o;

  Viz.page({
    state: Object.assign({}, base),
    scene3d: {
      orbit: { theta: -0.1, phi: 1.12, r: 12, target: [0.85, 1.2, 1.6] },
      setup(scene) {
        const origin = [0, 0, 0], end = [[2.7, 0, 0], [0, 3.5, 0], [0, 0, 4.6]];
        end.forEach((p, i) => { scene.polyline([origin, p], C.grid); scene.label(p, ['y₁', 'y₂', 'y₃'][i], C.dim); });
        const lines = [], point = (alpha, beta) => fitted({ alpha, beta });
        [-0.2, 0.5, 1, 1.5, 2.2].forEach(t => lines.push(scene.polyline([point(t, -0.2), point(t, 1.1)], C.dim)));
        [-0.2, 0, 0.5, 1.1].forEach(t => lines.push(scene.polyline([point(-0.2, t), point(2.2, t)], C.dim)));
        o = {
          lines, a1: scene.arrow(origin, a1, C.teal), a2: scene.arrow(origin, a2, C.orange),
          l1: scene.label([1.18, 0.85, 0.95], 'a₁', C.teal), l2: scene.label([-0.22, 1, 2.15], 'a₂', C.orange),
          y: scene.arrow(origin, y, C.blue), ly: scene.label([0.8, 2.35, 2.25], 'y', C.blue),
          fit: scene.arrow(origin, a1, C.yellow), p: scene.point(a1, C.yellow, 0.045),
          lp: scene.label(a1, 'Aθ', C.yellow), r: scene.arrow(a1, y, C.purple),
          lr: scene.label(y, 'r', C.purple), marks: [scene.polyline([origin, a1], C.purple), scene.polyline([origin, a2], C.purple)]
        };
      },
      update(scene, s) {
        const p = fitted(s), r = residual(s), length = Math.sqrt(loss(s));
        o.lines.forEach(line => { line.visible = s.plane; });
        o.y.visible = o.ly.visible = s.target;
        o.fit.visible = s.candidate; o.fit.set([0, 0, 0], p); o.p.set(p); o.p.visible = s.candidate;
        o.lp.set([p[0] + 0.18, p[1] - 0.12, p[2] + 0.2]); o.lp.visible = s.candidate;
        o.r.visible = s.residual; o.r.set(p, y);
        o.lr.set([p[0] + 0.5 * r[0] + 0.65, p[1] + 0.5 * r[1] + 0.05, p[2] + 0.5 * r[2] - 0.12]); o.lr.visible = s.residual;
        const orthogonal = Math.abs(dot(a1, r)) + Math.abs(dot(a2, r)) < 1e-8;
        [a1, a2].forEach((a, i) => {
          const h = 0.16, n = Math.hypot(...a), u = a.map(v => h * v / n), v = r.map(x => h * x / length);
          o.marks[i].set([p.map((x, j) => x + u[j]), p.map((x, j) => x + u[j] + v[j]), p.map((x, j) => x + v[j])]);
          o.marks[i].visible = s.normal && orthogonal;
        });
      }
    },
    readouts: [
      { label: 'θ = (α, β)', value: s => xyz([s.alpha, s.beta]) },
      { label: 'fitted Aθ', value: s => s.candidate ? xyz(fitted(s)) : 'add a candidate' },
      { label: '‖y − Aθ‖', value: s => s.residual ? Math.sqrt(loss(s)) : 'show residual', digits: 6 },
      { label: 'SSE = ‖r‖²', value: s => s.residual ? loss(s) : 'show residual', digits: 6 },
      { label: 'Aᵀr = (a₁·r, a₂·r)', value: s => s.residual ? xyz([dot(a1, residual(s)), dot(a2, residual(s))]) : 'show residual' }
    ],
    steps: [
      { title: 'Which output is nearest?', see: 'The teal arrow is a₁ = (1, 1, 1); the orange arrow is a₂ = (0, 1, 2), the columns of the lesson’s A. Which combination of them comes nearest to the observed target? The axes are output components y₁, y₂, y₃, with equal scales; α and β are weights, not scene coordinates.',
        say: 'Which combination of the columns comes nearest to the observed target?', enter(api) { enter(api, {}); } },
      { title: 'The reachable outputs form a plane', see: 'The grey grid outlines part of col(A), the plane spanned by the two columns. The yellow point is Aθ = αa₁ + βa₂; it starts at the teal column tip and moves within that plane as β increases while α stays fixed. The plane extends beyond the grid.',
        say: 'Every fitted output lies in the column plane.', enter(api) { enter(api, { plane: true, candidate: true }, { beta: 1 }); } },
      { title: 'The target is outside the plane', see: 'The blue arrow is the fixed observation vector y = (1, 2, 2). The yellow candidate has α = 1, β = 1, so Aθ = (1, 2, 3). Matching the first two observations misses the last one: no exact fit exists.',
        say: 'Matching the first two observations misses the third.', enter(api) { enter(api, { beta: 1, plane: true, candidate: true, target: true }); } },
      { title: 'Draw the leftover', see: 'The purple arrow from the yellow point to the blue tip is r = y − Aθ. At α = 1, β = 1 it is (0, 0, −1), with squared length 1. Its dot products with the columns are −1 and −2, so this residual is not perpendicular to the plane.',
        say: 'A residual of length one is not the shortest residual here.', enter(api) { enter(api, { beta: 1, plane: true, candidate: true, target: true, residual: true }); } },
      { title: 'Move to the perpendicular foot', see: 'The yellow point moves to α = 7/6, β = 1/2, the solution of the normal equations. There the purple residual is (−1/6, 1/3, −1/6), with SSE = 1/6. At the end, the purple corner marks show a right angle with each column direction.',
        say: 'At the perpendicular foot, the sum of squared errors is one sixth.',
        enter(api) { enter(api, { beta: 1, plane: true, candidate: true, target: true, residual: true, normal: true }, { alpha: 7 / 6, beta: 0.5 }); } },
      { title: 'The normal equations locate the minimum', see: 'At the yellow foot, both entries of Aᵀr vanish: AᵀAθ = Aᵀy. Move α or β away and the residual grows; the corner marks disappear unless both dot products vanish. A and y stay fixed, and the independent columns make this parameter solution unique.',
        say: 'The nearest output has a residual perpendicular to every column of A.',
        enter(api) { enter(api, { alpha: 7 / 6, beta: 0.5, plane: true, candidate: true, target: true, residual: true, normal: true }); } }
    ],
    controls: [
      { key: 'alpha', label: 'intercept α = θ₁', min: 0, max: 2, step: 1 / 60, digits: 3,
        change(api) { api.set({ plane: true, candidate: true, target: true, residual: true, normal: true }); } },
      { key: 'beta', label: 'slope β = θ₂', min: 0, max: 1, step: 1 / 60, digits: 3,
        change(api) { api.set({ plane: true, candidate: true, target: true, residual: true, normal: true }); } }
    ],
    predict: [
      { q: 'Before moving the sliders: for α = 1 and β = 0, what is SSE for y = (1, 2, 2)?', answer: 2, tol: 0.005, digits: 0,
        explain: 'Aθ = (1, 1, 1), so r = (0, 1, 1). SSE = 0² + 1² + 1² = 2.',
        reveal(api) { enter(api, { plane: true, candidate: true, target: true, residual: true }); } },
      { q: 'Subtract 3α + 3β = 5 from 3α + 5β = 6. What value of β makes both column dot products zero?', answer: 0.5, tol: 0.005, digits: 1,
        explain: 'Subtraction gives 2β = 1, hence β = 1/2. Substitution gives 3α = 7/2, hence α = 7/6.',
        reveal(api) { enter(api, { alpha: 7 / 6, beta: 0.5, plane: true, candidate: true, target: true, residual: true, normal: true }); } }
    ]
  });
})();
