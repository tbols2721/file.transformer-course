/* Lesson 026: the determinant examples, followed by the lesson's symmetric eigenvector example. */
(function () {
  'use strict';
  const C = Viz.colors, DEG = Math.PI / 180, I = [[1, 0], [0, 1]];
  const matrices = { area: [[2, 1], [0, 3]], reflection: [[-1, 0], [0, 1]], eigen: [[2, 1], [1, 2]] };
  const BASE = { matrix: 'area', t: 0, mode: 'area', angle: 0, lines: false };
  const reset = (api, values) => api.set(Object.assign({}, BASE, values));
  const matrix = s => matrices[s.matrix], current = s => MathX.mat2.lerp(I, matrix(s), s.t);
  const v = s => MathX.cx.cis(s.angle * DEG), av = s => MathX.mat2.apply(matrix(s), v(s));
  const angle = s => {
    const a = v(s), b = av(s);
    return Math.acos(MathX.clamp((a[0] * b[0] + a[1] * b[1]) / Math.hypot(...b), -1, 1)) / DEG;
  };
  const pair = a => '(' + a.map(x => Viz.fmt(x, 3)).join(', ') + ')';
  const showMatrix = a => '[' + a.map(row => '[' + row.join(', ') + ']').join(', ') + ']';

  Viz.page({
    view: { xmin: -4.2, xmax: 4.2, ymin: -4.2, ymax: 4.4, equal: true },
    state: Object.assign({}, BASE),
    draw(p, s) {
      p.clear().grid({ step: 1 }).axes({ step: 1, xlabel: 'first component', ylabel: 'second component' });
      if (s.mode === 'area') {
        const original = [[0, 0], [1, 0], [1, 1], [0, 1]], corners = original.map(x => MathX.mat2.apply(current(s), x));
        p.path(original, { close: true, color: C.dim, dash: [4, 5], width: 1 });
        p.path(corners, { close: true, color: C.blue, fill: C.yellow, fillAlpha: 0.15, width: 2.5 });
        const side = MathX.mat2.det(current(s)) < 0 ? -1 : 1;
        const names = ['O', 'P', 'Q', 'R'], offsets = [[-12 * side, 18], [12 * side, 18], [12 * side, -18], [-12 * side, -18]];
        corners.forEach((a, i) => {
          const b = corners[(i + 1) % 4];
          p.arrow(MathX.lerp(a[0], b[0], 0.35), MathX.lerp(a[1], b[1], 0.35), MathX.lerp(a[0], b[0], 0.68), MathX.lerp(a[1], b[1], 0.68), { color: C.blue, width: 2, head: 7 });
          p.dot(...a, { color: C.blue, r: 3 });
          p.text(names[i], ...a, { color: C.blue, dx: offsets[i][0], dy: offsets[i][1], align: offsets[i][0] < 0 ? 'right' : 'left' });
        });
        p.text('O → P → Q → R → O', -3.7, 3.9, { color: C.blue });
        p.text('yellow area = |det B| = ' + Viz.fmt(Math.abs(MathX.mat2.det(current(s))), 3), 0, -2.8, { color: C.yellow, align: 'center' });
      } else {
        const a = v(s), b = av(s), eig = MathX.mat2.eig(matrix(s));
        p.circle(0, 0, 1, { color: C.dim, width: 1, dash: [3, 5] });
        p.line(-3.2 * a[0], -3.2 * a[1], 3.2 * a[0], 3.2 * a[1], { color: C.dim, width: 1 });
        if (s.lines) eig.vectors.forEach((e, i) => {
          p.line(-3.4 * e[0], -3.4 * e[1], 3.4 * e[0], 3.4 * e[1], { color: C.yellow, width: 1, dash: [6, 5] });
          p.text('λ = ' + Viz.fmt(eig.values[i], 0), 3.4 * e[0], 3.4 * e[1], { color: C.yellow, dx: e[0] > 0.8 ? -12 : 14, dy: -22, align: e[0] > 0.8 ? 'right' : 'left' });
        });
        p.arrow(0, 0, ...a, { color: C.teal, width: 8 });
        p.arrow(0, 0, ...b, { color: C.orange, width: 3 });
        p.dot(...a, { color: C.teal, r: 6, ring: true });
        p.dot(...b, { color: C.orange, r: 3 });
        p.text('v', ...a, { color: C.teal, dx: -14, dy: -18, align: 'right' });
        p.text('Av', ...b, { color: C.orange, dx: 14, dy: 18 });
        const turn = Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]);
        if (Math.abs(turn) > 1e-6) p.path(MathX.linspace(s.angle * DEG, s.angle * DEG + turn, 40).map(t => MathX.cx.cis(t).map(x => 0.42 * x)), { color: C.yellow, width: 2 });
        p.text('teal input v; orange output Av', -3.7, 3.9, { color: C.dim });
      }
    },
    readouts: [
      { label: 'A (rows)', value: s => showMatrix(matrix(s)) },
      { label: 'det A', value: s => MathX.mat2.det(matrix(s)), digits: 3 },
      { label: 'det B; |det B| (moving square)', value: s => s.mode === 'area' ? Viz.fmt(MathX.mat2.det(current(s)), 3) + '; ' + Viz.fmt(Math.abs(MathX.mat2.det(current(s))), 3) : 'square hidden' },
      { label: 'v; Av', value: s => s.mode === 'vectors' ? pair(v(s)) + '; ' + pair(av(s)) : 'choose vector view' },
      { label: 'angle between v and Av (degrees)', value: s => s.mode === 'vectors' ? angle(s) : 'choose vector view', digits: 3 },
      { label: '‖Av‖ (with ‖v‖ = 1)', value: s => s.mode === 'vectors' ? Math.hypot(...av(s)) : 'choose vector view', digits: 3 },
      { label: 'real eigenvalues λ', value: s => s.mode === 'vectors' ? MathX.mat2.eig(matrix(s)).values.map(x => Viz.fmt(x, 3)).join(', ') : 'choose vector view' }
    ],
    steps: [
      { title: 'What happens to the square’s area?', see: 'The blue boundary encloses the unit square, with its area shaded yellow. Follow the corner order O, P, Q, R and back to O: it runs counterclockwise. How will the area and this order change when A moves the square?',
        say: 'the determinant will measure signed area.', enter(api) { reset(api); } },
      { title: 'The columns span an area', see: 'The blue boundary moves to the lesson’s parallelogram for A = [[2, 1], [0, 3]]; the grey dashed square stays at the start. At the end its base is 2, its height is 3, and its yellow area is 6. The corner order stays counterclockwise, and det A = 6.',
        say: 'two times three minus one times zero is six, the signed area.',
        enter(api) { reset(api); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'A negative determinant reverses the order', see: 'Now the lesson’s reflection A = [[−1, 0], [0, 1]] moves the square across the vertical axis. It passes through a flat shape, then ends with the blue corner order running clockwise. The final yellow area is 1, but det A = −1.',
        say: 'the area is positive, while the negative determinant records a reversal.',
        enter(api) { reset(api, { matrix: 'reflection' }); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'Use the eigenvector example next', see: 'Now A = [[2, 1], [1, 2]], the lesson’s eigenvector example. The blue square moves to the parallelogram with edges (2, 1) and (1, 2); at the end its yellow area is det A = 3. Area describes the whole shape, but does not say which directions stay on their own lines.',
        say: 'area alone does not tell me how each direction changes.',
        enter(api) { reset(api, { matrix: 'eigen' }); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'Sweep a unit vector around the circle', see: 'The square is hidden; the grey circle marks unit length. Teal v sweeps around it, while orange Av follows the same fixed matrix; the grey straight line follows v. The yellow arc measures the angle between the arrows: most directions leave their own line.',
        say: 'most input directions turn when the matrix acts.',
        enter(api) { reset(api, { matrix: 'eigen', t: 1, mode: 'vectors', angle: -180 }); api.animate({ angle: 180 }, 4000, 'inOut'); } },
      { title: 'One line stretches by three', see: 'The yellow dashed lines mark the eigen-directions. Teal v turns onto the line through (1, 1); at the end orange Av lies on that line and is 3 times as long. This is Av = 3v, so the angle between the arrows is zero.',
        say: 'on this line, A v equals three v.',
        enter(api) { reset(api, { matrix: 'eigen', t: 1, mode: 'vectors', lines: true }); api.animate({ angle: 45 }, 1600, 'inOut'); } },
      { title: 'The other line is unchanged', see: 'Teal v turns onto the other yellow line, through (1, −1). At the end Av = v: the orange arrow lies inside the teal arrow, which remains visible at its sides and tip. This eigenvalue is 1; both lengths are 1 and the angle is zero.',
        say: 'on this line, A v equals v.',
        enter(api) { reset(api, { matrix: 'eigen', t: 1, mode: 'vectors', lines: true, angle: 45 }); api.animate({ angle: -45 }, 1600, 'inOut'); } },
      { title: 'Signed area and directions that stay on a line', see: 'For this A, det A = 3 and the yellow eigen-lines have λ = 3 and λ = 1. An eigenvector satisfies Av = λv: the orange output stays on the teal input’s line. Try the reflection in vector view too: a negative eigenvalue reverses the arrow along its line.',
        say: 'the determinant gives signed area; A v equals lambda v defines an eigenvector.',
        enter(api) { reset(api, { matrix: 'eigen', t: 1, mode: 'vectors', lines: true, angle: -45 }); api.animate({ angle: 45 }, 1600, 'inOut'); } }
    ],
    controls: [
      { key: 'matrix', label: 'matrix A', type: 'choice', options: [['area', 'area example: [[2, 1], [0, 3]]'], ['reflection', 'reflection: [[−1, 0], [0, 1]]'], ['eigen', 'eigenvector example: [[2, 1], [1, 2]]']] },
      { key: 'mode', label: 'picture', type: 'choice', options: [['area', 'square and signed area'], ['vectors', 'unit vector and its image']] },
      { key: 't', label: 'square motion t; B = (1 − t)I + tA', min: 0, max: 1, step: 0.01, digits: 2, change(api) { api.set({ mode: 'area' }); } },
      { key: 'angle', label: 'unit vector angle (degrees)', min: -180, max: 180, step: 1, digits: 0, change(api) { api.set({ mode: 'vectors', t: 1 }); } },
      { key: 'lines', label: 'show eigen-directions in vector view', type: 'check' }
    ],
    predict: [
      { q: 'For A = [[2, 1], [1, 2]], what is the area of the image of the unit square?', answer: 3, tol: 0.005, digits: 3,
        explain: 'det A = 2 × 2 − 1 × 1 = 3. The area is |3| = 3.',
        reveal(api) { reset(api, { matrix: 'eigen' }); api.animate({ t: 1 }, 1800, 'inOut'); } },
      { q: 'For A = [[2, 1], [1, 2]], a unit v lies along (1, −1). What is ‖Av‖?', answer: 1, tol: 0.005, digits: 3,
        explain: 'A(1, −1) = (2 − 1, 1 − 2) = (1, −1), so λ = 1. A unit vector on this line keeps its length 1.',
        reveal(api) { reset(api, { matrix: 'eigen', t: 1, mode: 'vectors', lines: true, angle: -45 }); } }
    ]
  });
})();
