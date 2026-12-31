/* Lesson 047: the Hessian test at the origin of a centred quadratic. */
(function () {
  'use strict';
  const C = Viz.colors, K = 0.12, R = 1.4;
  const cases = { bowl: [6, 2, 6], dome: [-2, 0, -8], saddle: [2, 4, 2], trough: [2, 2, 2] };
  const H = s => [[s.a, s.b], [s.b, s.c]];
  const f = (s, x, y) => (s.a * x * x + 2 * s.b * x * y + s.c * y * y) / 2;
  function eig(s) {
    const e = MathX.mat2.eig(H(s));
    // For a repeated eigenvalue the kit returns the same vector twice; choose an orthonormal basis.
    if (Math.abs(e.values[0] - e.values[1]) < 1e-10) e.vectors = [[1, 0], [0, 1]];
    return e;
  }
  function verdict(s) {
    const [u, v] = eig(s).values, eps = 1e-9;
    if (u > eps && v < -eps) return 'saddle';
    if (v > eps) return 'strict local minimum';
    if (u < -eps) return 'strict local maximum';
    return 'zero curvature: test inconclusive';
  }
  function reset(api, shape, first, second, extent) {
    const [a, b, c] = cases[shape];
    api.set({ shape, a, b, c, first, second, extent1: extent, extent2: extent });
  }
  let o;
  Viz.page({
    state: { shape: 'bowl', a: 6, b: 2, c: 6, first: false, second: false, extent1: 1.2, extent2: 1.2 },
    scene3d: {
      orbit: { theta: -1.1, phi: 1.05, r: 11.3, target: [0, 0, 0] },
      setup(scene) {
        scene.floor(1.8, 0.3, C.grid); scene.axes(1.8, 3);
        o = { surf: scene.surface(() => 0, { xmin: -R, xmax: R, ymin: -R, ymax: R, n: 48, opacity: 0.52 }),
          origin: scene.point([0, 0, 0], C.yellow, 0.055),
          directions: [C.teal, C.orange].map(c => scene.arrow([0, 0, 0], [1, 0, 0], c)),
          slices: [C.teal, C.orange].map(c => scene.polyline([[0, 0, 0], [1, 0, 0]], c)),
          labels: [C.teal, C.orange].map(c => scene.label([0, 0, 0], '', c)) };
      },
      update(scene, s) {
        const e = eig(s);
        o.surf.update((x, y) => K * f(s, x, y));
        e.vectors.forEach((v, i) => {
          const visible = i === 0 ? s.first : s.second, l = e.values[i], extent = i === 0 ? s.extent1 : s.extent2;
          o.directions[i].set([-1.65 * v[0], -1.65 * v[1], 0], [1.65 * v[0], 1.65 * v[1], 0]);
          o.slices[i].set(MathX.linspace(-extent, extent, 81).map(t => [t * v[0], t * v[1], K * l * t * t / 2 + 0.008]));
          o.labels[i].set([1.25 * v[0], 1.25 * v[1], K * l * 1.2 * 1.2 / 2 + 0.23], 'λ' + (i === 0 ? '₁' : '₂') + ' = ' + Viz.fmt(l, 2));
          o.directions[i].visible = o.slices[i].visible = visible;
          o.labels[i].visible = visible && extent >= 1.19;
        });
      }
    },
    readouts: [
      { label: 'H = [[a, b], [b, c]]', value: s => '[[' + Viz.fmt(s.a, 2) + ', ' + Viz.fmt(s.b, 2) + '], [' + Viz.fmt(s.b, 2) + ', ' + Viz.fmt(s.c, 2) + ']]' },
      { label: 'λ₁ (teal)', value: s => eig(s).values[0], digits: 2 },
      { label: 'λ₂ (orange)', value: s => eig(s).values[1], digits: 2 },
      { label: 'det H = ac − b²', value: s => MathX.mat2.det(H(s)), digits: 2 },
      { label: 'tr H = a + c', value: s => MathX.mat2.trace(H(s)), digits: 2 },
      { label: 'Hessian test at the origin', value: verdict }
    ],
    steps: [
      { title: 'Which directions decide the shape?', see: 'The height-shaded surface is the lesson’s bowl f(x,y) = 3x² + 2xy + 3y², with a yellow critical point at the origin. Which directions tell us whether nearby values rise or fall? Heights are drawn at 0.12 times their true values; the floor coordinates keep their true scale.',
        say: 'At a critical point, I want to know whether the function rises or falls around it.',
        enter(api) { reset(api, 'bowl', false, false, 1.2); } },
      { title: 'Cut along an eigenvector', see: 'The teal floor arrow marks a unit eigenvector’s direction, and the teal curve grows along the surface above it. For unit v₁, the slice is f(tv₁) = λ₁t²/2 = 4t², so its second derivative is λ₁ = 8. The arrow marks a direction, not the eigenvalue’s size.',
        say: 'Along a unit eigenvector, the second derivative is its eigenvalue.',
        enter(api) { reset(api, 'bowl', true, false, 1.2); api.set({ extent1: 0.15 }); api.animate({ extent1: 1.2 }, 1600, 'inOut'); } },
      { title: 'Add the perpendicular slice', see: 'The orange floor arrow and orange slice add the other eigen-direction while the bowl stays fixed. Its curvature is λ₂ = 4, so both slices bend upward. In eigenvector coordinates f = 4z₁² + 2z₂²; the origin is a strict minimum.',
        say: 'Both eigenvalues are positive, so this critical point is a strict local minimum.',
        enter(api) { reset(api, 'bowl', true, true, 1.2); api.set({ extent2: 0.15 }); api.animate({ extent2: 1.2 }, 1600, 'inOut'); } },
      { title: 'A dome falls in both directions', see: 'The surface changes to the lesson’s exercise −x² − 4y². The teal and orange slices now bend downward, with eigenvalues −2 and −8. Both are negative, so the origin is a strict maximum.',
        say: 'Both eigenvalues are negative, so this critical point is a strict local maximum.',
        enter(api) { reset(api, 'bowl', true, true, 1.2); api.set({ shape: 'dome' }); api.animate({ a: -2, b: 0, c: -8 }, 2200, 'inOut'); } },
      { title: 'A saddle rises and falls', see: 'The surface changes from the bowl to x² + 4xy + y². The teal slice keeps rising, but the orange slice bends downward; their final curvatures are 6 and −2. The determinant is −12, so the signs differ and the origin is a saddle.',
        say: 'Opposite eigenvalue signs give a saddle at this critical point.',
        enter(api) { reset(api, 'bowl', true, true, 1.2); api.set({ shape: 'saddle' }); api.animate({ a: 2, b: 4, c: 2 }, 2200, 'inOut'); } },
      { title: 'Zero curvature leaves the test open', see: 'The surface changes to (x + y)², with λ₁ = 4 and λ₂ = 0. The orange slice becomes straight along its floor arrow: the whole line y = −x has the same height. This exact quadratic has a non-strict minimum, but a zero eigenvalue leaves higher-order terms undecided for a general function. At a C² critical point, eigenvalue signs classify the definite and indefinite cases; zero curvature can leave the Hessian test inconclusive.',
        say: 'A zero eigenvalue does not decide what higher order terms do along the flat direction.',
        enter(api) { reset(api, 'saddle', true, true, 1.2); api.set({ shape: 'trough' }); api.animate({ b: 2 }, 1800, 'inOut'); } }
    ],
    controls: [
      { key: 'shape', label: 'lesson quadratic', type: 'choice', options: [['bowl', 'bowl: 3x² + 2xy + 3y²'], ['dome', 'dome: −x² − 4y²'], ['saddle', 'saddle: x² + 4xy + y²'], ['trough', 'trough: (x + y)²'], ['custom', 'custom Hessian']],
        change(api) { if (cases[api.state.shape]) reset(api, api.state.shape, true, true, 1.2); } },
      ...['a', 'b', 'c'].map(key => ({ key, label: 'Hessian entry ' + key, min: key === 'b' ? -4 : -8, max: key === 'b' ? 4 : 8, step: 0.1, digits: 2,
        change(api) { api.set({ shape: 'custom', a: api.state.a, b: api.state.b, c: api.state.c, first: true, second: true, extent1: 1.2, extent2: 1.2 }); } }))
    ],
    predict: [
      { q: 'For H = [[2, 4], [4, 2]], what is det H?', answer: -12, tol: 0.005, digits: 0,
        explain: 'det H = 2 × 2 − 4 × 4 = 4 − 16 = −12. A negative product means opposite eigenvalue signs.',
        reveal(api) { reset(api, 'saddle', true, true, 1.2); } },
      { q: 'For H = [[2, 2], [2, 2]], the larger eigenvalue is 4. What is the other eigenvalue?', answer: 0, tol: 0.005, digits: 0,
        explain: 'The trace is 2 + 2 = 4, the sum of the eigenvalues. The other eigenvalue is 4 − 4 = 0.',
        reveal(api) { reset(api, 'trough', true, true, 1.2); } }
    ]
  });
})();
