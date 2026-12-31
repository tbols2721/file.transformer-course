/* Lesson 024: reversible operations on its two-equation picture and its singular matrix. */
(function () {
  'use strict';
  const C = Viz.colors, F = x => MathX.fmt(x, 2).replace(/-/g, '−');
  const base = { mode: 'original', progress: 0, rhs: '7' };
  const start = (api, values) => api.set(Object.assign({}, base, values));
  const rows = s => {
    const t = MathX.clamp(s.progress, 0, 1);
    if (s.mode === 'swap') return [[3, 1, 7], [1, 2, 4]];
    if (s.mode === 'scale') return [[1, 2, 4].map(x => x * (1 + t)), [3, 1, 7]];
    if (s.mode === 'eliminate') return [[1, 2, 4], [3 - 3 * t, 1 - 6 * t, 7 - 12 * t]];
    if (s.mode === 'normalize') return [[1, 2, 4], [0, 1, 1]];
    if (s.mode === 'finish') return [[1, 2 - 2 * t, 4 - 2 * t], [0, 1, 1]];
    if (s.mode === 'singular') return [[1, 2, 3], [2 - 2 * t, 4 - 4 * t, Number(s.rhs) - 6 * t]];
    return [[1, 2, 4], [3, 1, 7]];
  };
  // Intersect ax + by = c with the current plot rectangle, including vertical lines.
  function line(p, row, box, options) {
    const [a, b, c] = row, hits = [];
    const add = (x, y) => {
      if (x >= box.xmin - 1e-8 && x <= box.xmax + 1e-8 && y >= box.ymin - 1e-8 && y <= box.ymax + 1e-8 &&
          !hits.some(q => Math.hypot(q[0] - x, q[1] - y) < 1e-8)) hits.push([x, y]);
    };
    if (Math.abs(b) > 1e-12) { add(box.xmin, (c - a * box.xmin) / b); add(box.xmax, (c - a * box.xmax) / b); }
    if (Math.abs(a) > 1e-12) { add((c - b * box.ymin) / a, box.ymin); add((c - b * box.ymax) / a, box.ymax); }
    if (hits.length >= 2) p.line(...hits[0], ...hits[1], options);
  }
  const verdict = s => s.mode !== 'singular' ? 'one solution: (2, 1)' : Number(s.rhs) === 6 ? 'infinitely many solutions' : 'no solution';
  Viz.page({
    view: { xmin: -2, xmax: 8, ymin: -2.5, ymax: 5.5, equal: true },
    state: base,
    draw(p, s) {
      const M = rows(s), b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      const X = f => b.xmin + f * w, Y = f => b.ymin + f * h;
      const box = { xmin: X(0.04), xmax: X(0.65), ymin: Y(0.09), ymax: Y(0.92) };
      p.clear().grid({ step: 1 }).axes({ step: 1, ticks: false });
      p.text('x', box.xmax, 0, { color: C.dim, dx: -12, dy: 18 });
      p.text('y', 0, box.ymax, { color: C.dim, dx: -16, dy: 12 });
      if (s.mode === 'singular') line(p, [2, 4, Number(s.rhs)], box, { color: C.orange, width: 1, alpha: 0.4, dash: [2, 6] });
      line(p, M[0], box, { color: C.teal, width: 4 });
      line(p, M[1], box, { color: C.orange, width: 3, dash: [8, 5] });
      if (s.mode !== 'singular') {
        p.dot(2, 1, { color: C.yellow, r: 6 }); p.text('(2, 1)', 2, 1, { color: C.yellow, dx: 13, dy: 20 });
      }
      // Reserve a bounds-relative panel beside the lines, independent of the canvas shape.
      p.rect(X(0.68), Y(0.04), w * 0.30, h * 0.90, { fill: C.panel, fillAlpha: 1, width: 0 });
      const cx = X(0.84), cols = [X(0.74), X(0.81), X(0.93)];
      p.text('[ A | b ]', cx, Y(0.83), { color: C.text, align: 'center', mono: true });
      for (let i = 0; i < 2; i++) {
        const y = Y(0.70 - 0.12 * i), color = i ? C.orange : C.teal;
        M[i].forEach((v, j) => p.text(F(v), cols[j], y, { color, align: 'center', mono: true, size: 12 }));
      }
      p.line(X(0.865), Y(0.53), X(0.865), Y(0.75), { color: C.dim, width: 1 });
      const zero = M[1][0] === 0 && M[1][1] === 0;
      const note = zero ? '0 = ' + F(M[1][2]) : s.mode === 'finish' && s.progress === 1 ? 'x = 2; y = 1' : 'Rows are equations';
      p.text(note, cx, Y(0.39), { color: zero ? C.yellow : C.text, align: 'center', size: 13 });
      p.text(zero ? (M[1][2] === 0 ? 'no extra constraint' : 'contradiction') : 'teal first; orange second', cx, Y(0.31), { color: C.dim, align: 'center', size: 11 });
      p.text(s.mode === 'singular' ? 'Faint orange: original second equation' : 'Yellow point satisfies both equations', X(0.35), Y(0.04), { color: C.dim, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'first augmented row', value: s => '[' + rows(s)[0].map(F).join('  ') + ']' },
      { label: 'second augmented row', value: s => '[' + rows(s)[1].map(F).join('  ') + ']' },
      { label: 'solution set', value: verdict },
      { label: 'residuals at (2, 1), regular system', value: s => s.mode === 'singular' ? '—' : rows(s).map(r => F(2 * r[0] + r[1] - r[2])).join(', ') }
    ],
    steps: [
      { title: 'Can the equations change without moving their solution?', see: 'The teal line is x + 2y = 4, and the dashed orange line is 3x + y = 7. Their yellow crossing is (2, 1); the panel beside them holds the augmented matrix. Can we make the equations easier while keeping exactly the same solutions?',
        say: 'A solution must satisfy both equations at once.', enter(api) { start(api, {}); } },
      { title: 'Swap the rows', see: 'The rows exchange places, so the teal and orange colours exchange lines. The two geometric lines and their crossing stay fixed. Swapping again recovers the original matrix, which is why this operation is safe.',
        say: 'Changing the order of the equations does not change their common solutions.', enter(api) { start(api, { mode: 'swap' }); } },
      { title: 'Scale a whole row by a nonzero number', see: 'Reset to the original order, then multiply the teal row by a factor that grows from 1 to 2. It ends at [2, 4 | 8], but the teal line stays fixed. Dividing the whole row by 2 reverses this operation; the factor must never be zero.',
        say: 'I multiply every entry, including the right hand side, by the same nonzero number.', enter(api) { start(api, { mode: 'scale' }); api.animate({ progress: 1 }, 1800, 'inOut'); } },
      { title: 'Eliminate x from the second row', see: 'Reset to the original matrix, then apply R₂ ← R₂ − 3R₁. The dashed orange line turns through the yellow point until its row is [0, −5 | −5], a horizontal line. The teal row stays available, so adding 3R₁ back undoes the change.',
        say: 'Row two minus three times row one removes x and preserves the crossing.', enter(api) { start(api, { mode: 'eliminate' }); api.animate({ progress: 1 }, 2400, 'inOut'); } },
      { title: 'Read y without moving its line', see: 'Apply R₂ ← (−1/5)R₂ to [0, −5 | −5], giving [0, 1 | 1]. The dashed orange line is still y = 1, and the teal line still crosses it at (2, 1). The row changes in one step: interpolating its multiplier through zero would erase the equation.',
        say: 'Negative five y equals negative five, so y equals one.', enter(api) { start(api, { mode: 'normalize', progress: 1 }); } },
      { title: 'Substitute back, then read both coordinates', see: 'With y = 1, the first equation gives x = 4 − 2 × 1 = 2. The equivalent operation R₁ ← R₁ − 2R₂ turns the teal line vertical while orange stays horizontal. The final matrix says x = 2 and y = 1, with the same yellow crossing.',
        say: 'Back substitution gives x equals two, and full reduction displays both answers.', enter(api) { start(api, { mode: 'finish' }); api.animate({ progress: 1 }, 2200, 'inOut'); } },
      { title: 'A singular system with no crossing', see: 'Switch to A = [[1, 2], [2, 4]] and b = (3, 7): the original lines are parallel; faint orange keeps the original second line visible. R₂ ← R₂ − 2R₁ moves the current dashed orange line out of view and leaves [0, 0 | 1]. That row means 0 = 1, so no point solves the system.',
        say: 'Zero coefficients with a nonzero right hand side mean no solution.', enter(api) { start(api, { mode: 'singular', rhs: '7' }); api.animate({ progress: 1 }, 2600, 'inOut'); } },
      { title: 'The same singular matrix can have many solutions', see: 'Change only b to (3, 6): the two original lines now coincide. R₂ ← R₂ − 2R₁ leaves [0, 0 | 0], which adds no constraint, and the teal line x + 2y = 3 remains. Every point (3 − 2t, t) solves Ax = b; the right hand side decides whether this singular system is consistent.',
        say: 'A zero row can leave a free variable; singular does not mean no solution.', enter(api) { start(api, { mode: 'singular', rhs: '6' }); api.animate({ progress: 1 }, 2200, 'inOut'); } }
    ],
    controls: [
      { key: 'mode', label: 'operation to inspect', type: 'choice', options: [['original', 'original system'], ['swap', 'swap rows'], ['scale', 'scale first row'], ['eliminate', 'remove x from second row'], ['normalize', 'normalize second row'], ['finish', 'remove y from first row'], ['singular', 'singular system']], change(api) { api.set({ progress: 0 }); } },
      { key: 'progress', label: 'operation progress (swap and normalize are discrete)', min: 0, max: 1, step: 0.01 },
      { key: 'rhs', label: 'singular right hand side (selects singular system)', type: 'choice', options: [['7', '(3, 7): parallel'], ['6', '(3, 6): identical']], change(api) { api.set({ mode: 'singular', progress: 0 }); } }
    ],
    predict: [
      { q: 'From [1, 2 | 4] and [3, 1 | 7], apply R₂ ← R₂ − 3R₁. What is the new right hand side of row two?', answer: -5, tol: 0.005, digits: 0,
        explain: '7 − 3 × 4 = 7 − 12 = −5. The whole new row is [0, −5 | −5].', reveal(api) { start(api, { mode: 'eliminate', progress: 1 }); } },
      { q: 'For [1, 2 | 3] and [2, 4 | 7], apply R₂ ← R₂ − 2R₁. What number remains after the bar in row two?', answer: 1, tol: 0.005, digits: 0,
        explain: '7 − 2 × 3 = 1. The coefficients are 2 − 2 × 1 = 0 and 4 − 2 × 2 = 0, so the row says 0 = 1.', reveal(api) { start(api, { mode: 'singular', rhs: '7', progress: 1 }); } }
    ]
  });
})();
