/* Lesson 023's square-map example is M, not the earlier rectangular matrix A. */
(function () {
  'use strict';
  const C = Viz.colors, I = [[1, 0], [0, 1]];
  const matrices = { lesson: [[2, 1], [0, -1]], rotation: MathX.mat2.rotation(Math.PI / 2), shear: [[1, 1], [0, 1]], flat: [[1, 1], [0, 0]] };
  const BASE = { matrix: 'lesson', t: 0, x1: 1, x2: 1, layer: 0 };
  const reset = (api, values) => api.set(Object.assign({}, BASE, values));
  const matrix = s => matrices[s.matrix], current = s => MathX.mat2.lerp(I, matrix(s), s.t);
  const pair = v => '(' + v.map(x => Viz.fmt(x, 2)).join(', ') + ')';
  const showMatrix = m => '[' + m.map(row => '[' + row.map(x => Viz.fmt(x, 2)).join(', ') + ']').join(', ') + ']';
  const explore = api => api.set({ layer: 2 });

  Viz.page({
    view: { xmin: -6.8, xmax: 6.8, ymin: -3.8, ymax: 3.8, equal: true },
    state: Object.assign({}, BASE),
    draw(p, s) {
      const B = current(s), apply = v => MathX.mat2.apply(B, v), c1 = apply([1, 0]), c2 = apply([0, 1]);
      p.clear().axes({ step: 1, ticks: false, xlabel: 'first component', ylabel: 'second component' });
      const lines = [];
      for (let k = -2; k <= 2; k++) {
        lines.push([apply([k, -2]), apply([k, 2])], [apply([-2, k]), apply([2, k])]);
      }
      p.segments(lines, { color: C.blue, width: 1, alpha: 0.5 });
      p.path([[0, 0], [1, 0], [1, 1], [0, 1]], { close: true, color: C.dim, dash: [4, 5], width: 1 });
      p.path([[0, 0], [1, 0], [1, 1], [0, 1]].map(apply), { close: true, color: C.blue, fill: C.blue, fillAlpha: 0.16, width: 2.5 });
      if (s.layer >= 1) {
        p.arrow(0, 0, ...c1, { color: C.teal, width: 5 });
        p.arrow(0, 0, ...c2, { color: C.orange, width: 3 });
        p.dot(...c1, { color: C.teal, r: 5, ring: true });
        p.dot(...c2, { color: C.orange, r: 3 });
        p.text('B e₁', ...c1, { color: C.teal, dx: 10, dy: -22 });
        p.text('B e₂', ...c2, { color: C.orange, dx: -10, dy: 20, align: 'right' });
      }
      if (s.layer >= 2) {
        const first = c1.map(x => s.x1 * x), end = apply([s.x1, s.x2]);
        p.arrow(0, 0, ...first, { color: C.teal, width: 2, dash: [3, 5] });
        p.arrow(...first, ...end, { color: C.orange, width: 2, dash: [3, 5] });
        p.dot(...first, { color: C.teal, r: 3 });
        p.arrow(0, 0, ...end, { color: C.yellow, width: 2.5 });
        p.dot(...end, { color: C.yellow, r: 5, ring: true });
        p.text('Bx', ...end, { color: C.yellow, dx: 12, dy: -4 });
      }
      p.dot(0, 0, { color: C.dim, r: 3 });
      p.text('B = (1 − t)I + tM', -6, 3.2, { color: C.dim });
      if (Math.abs(MathX.mat2.det(B)) < 1e-8) p.text('The blue square has zero area here.', 0, -3.2, { color: C.yellow, align: 'center' });
    },
    readouts: [
      { label: 'target matrix M (rows)', value: s => showMatrix(matrix(s)) },
      { label: 't', value: s => s.t, digits: 3 },
      { label: 'current B = (1 − t)I + tM', value: s => showMatrix(current(s)) },
      { label: 'B e₁; B e₂ (current columns)', value: s => pair(MathX.mat2.apply(current(s), [1, 0])) + '; ' + pair(MathX.mat2.apply(current(s), [0, 1])) },
      { label: 'x = x₁e₁ + x₂e₂', value: s => pair([s.x1, s.x2]) },
      { label: 'Bx = x₁(B e₁) + x₂(B e₂)', value: s => pair(MathX.mat2.apply(current(s), [s.x1, s.x2])) },
      { label: 'Mx (destination at t = 1)', value: s => pair(MathX.mat2.apply(matrix(s), [s.x1, s.x2])) }
    ],
    steps: [
      { title: 'Where will the unit square go?', see: 'The blue grid and blue unit square begin in their original positions. Where does M = [[2, 1], [0, −1]] send them? This is the matrix part of the lesson’s square-map example, with no bias added.',
        say: 'where does this matrix send the unit square?', enter(api) { reset(api); } },
      { title: 'The columns carry the basis vectors', see: 'The teal arrow follows e₁ and the orange arrow follows e₂ as the blue grid moves. At t = 1 they end at (2, 0) and (1, −1), the columns of M; the grey dashed square marks the starting shape. The origin stays fixed, and the moving matrix is B = (1 − t)I + tM.',
        say: 'column one is where e one lands, and column two is where e two lands.',
        enter(api) { reset(api, { layer: 1 }); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'Build an input from the basis', see: 'Back at t = 0, the yellow arrow is x = (1, 1). Follow the teal contribution along e₁, then the orange contribution along e₂ from its tip. These add to x = x₁e₁ + x₂e₂.',
        say: 'x is x one times e one plus x two times e two.', enter(api) { reset(api, { layer: 2 }); } },
      { title: 'The same coefficients reach the output', see: 'The yellow sum and its teal and orange contributions move with the blue grid. At t = 1, Mx = (2, 0) + (1, −1) = (3, −1). The coefficients stay fixed while the basis arrows become the columns.',
        say: 'M x is x one times column one plus x two times column two.',
        enter(api) { reset(api, { layer: 2 }); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'A shear preserves the sums too', see: 'Now M is the lesson’s shear [[1, 1], [0, 1]]. The blue grid slants; the teal horizontal basis arrow stays fixed while the orange vertical basis arrow tilts. Each family of grid lines stays straight, parallel and evenly spaced: this follows from preserving addition and scaling.',
        say: 'a linear map preserves sums and scalar multiples.',
        enter(api) { reset(api, { layer: 2, matrix: 'shear' }); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'A linear map can flatten the plane', see: 'Now M = [[1, 1], [0, 0]], so both columns end at (1, 0). The blue square flattens onto the horizontal line, and grid lines merge or collapse to points. Teal and orange overlap; linearity does not require an inverse.',
        say: 'a linear map can lose a direction and still preserve sums.',
        enter(api) { reset(api, { layer: 2, matrix: 'flat' }); api.animate({ t: 1 }, 2400, 'inOut'); } },
      { title: 'The columns determine the whole map', see: 'The lesson’s matrix returns, with the yellow output built from the teal and orange columns. Mx = x₁(column 1) + x₂(column 2); vary the input or choose another matrix. The slider interpolates entries: the quarter-turn choice shrinks on the way, and the lesson matrix passes through a flat grid.',
        say: 'the columns and the input coefficients determine M x.',
        enter(api) { reset(api, { layer: 2 }); api.animate({ t: 1 }, 2400, 'inOut'); } }
    ],
    controls: [
      { key: 't', label: 'move from I to M', min: 0, max: 1, step: 0.01, digits: 2, change: explore },
      { key: 'matrix', label: 'target matrix M', type: 'choice', options: [['lesson', 'lesson M: [[2, 1], [0, −1]]'], ['rotation', 'quarter-turn: [[0, −1], [1, 0]]'], ['shear', 'shear: [[1, 1], [0, 1]]'], ['flat', 'flatten: [[1, 1], [0, 0]]']], change(api) { api.set({ layer: 2, t: 0 }); api.animate({ t: 1 }, 2000, 'inOut'); } },
      { key: 'x1', label: 'input coefficient x₁', min: -1.5, max: 1.5, step: 0.1, digits: 1, change: explore },
      { key: 'x2', label: 'input coefficient x₂', min: -1.5, max: 1.5, step: 0.1, digits: 1, change: explore }
    ],
    predict: [
      { q: 'For the lesson M = [[2, 1], [0, −1]], take x = (1, −1). What is the first component of Mx?', answer: 1, tol: 0.005, digits: 2,
        explain: 'Mx = 1 × (2, 0) − 1 × (1, −1) = (1, 1). Its first component is 1.',
        reveal(api) { reset(api, { layer: 2, x1: 1, x2: -1 }); api.animate({ t: 1 }, 1800, 'inOut'); } },
      { q: 'For M = [[1, 1], [0, 0]], take x = (1, −1). What is the length of Mx?', answer: 0, tol: 0.005, digits: 2,
        explain: 'Mx = (1 − 1, 0) = (0, 0), whose length is 0. A nonzero input can disappear.',
        reveal(api) { reset(api, { layer: 2, matrix: 'flat', x1: 1, x2: -1 }); api.animate({ t: 1 }, 1800, 'inOut'); } }
    ]
  });
})();
