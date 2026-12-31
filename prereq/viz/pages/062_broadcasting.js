/* Lesson 062: the column and row from snippet 062-07, reused without copying operands. */
(function () {
  'use strict';
  const C = Viz.colors, a = [[10], [20], [30]], b = [[1, 2, 3, 4]];
  const total = a.map(row => b[0].map(value => row[0] + value));
  function reset(api, values) { api.set(Object.assign({ mode: 'lesson', aligned: false, stretchA: 0, stretchB: 0, cells: 0 }, values)); }
  function cell(p, x, y, value, color, reused, alpha) {
    p.rect(x, y, 0.9, 0.9, { color, fill: color, fillAlpha: 0.12 * alpha, alpha, width: reused ? 1 : 2, dash: reused ? [3, 3] : [] });
    p.text(String(value), x + 0.45, y + 0.45, { color, align: 'center', size: 13, alpha });
  }
  Viz.page({
    view: { xmin: -1, xmax: 15, ymin: 0, ymax: 11.5, equal: true },
    state: { mode: 'lesson', aligned: false, stretchA: 0, stretchB: 0, cells: 0 },
    draw(p, s) {
      const fail = s.mode === 'fail', count = Math.round(s.cells);
      p.clear();
      p.text(fail ? 'a · (3,)' : 'a · (3, 1)', 0, 7.4, { color: C.teal });
      p.text(s.mode === 'lesson' ? 'b · (1, 4)' : 'b · (4,)', 5, 7.4, { color: C.orange });
      if (s.aligned) {
        // The two shape strings have their final axes at the same x position.
        p.text(fail ? 'a       3' : 'a   3   1', 7, 10.8, { color: C.teal, mono: true, align: 'center' });
        p.text(fail ? 'b       4' : 'b   1   4', 7, 9.9, { color: C.orange, mono: true, align: 'center' });
        p.text(fail ? '3 ≠ 4; neither is 1' : s.mode === 'flat' ? 'pad the missing leading axis with 1' : 'compare axes from right to left ←', 7, 8.6, { color: C.dim, align: 'center', size: 12 });
        p.arrow(10.7, 10.3, 9, 10.3, { color: C.dim, width: 1 });
      }
      if (fail) {
        a.forEach((row, j) => cell(p, j, 5.8, row[0], C.teal, false, 1));
        b[0].forEach((value, j) => cell(p, 5 + j, 5.8, value, C.orange, false, 1));
        p.text('ValueError · no result grid', 7, 3.4, { color: C.yellow, align: 'center' });
        return;
      }
      for (let i = 0; i < 3; i++) {
        cell(p, 0, 5.8 - i, a[i][0], C.teal, false, 1);
        for (let j = 1; j < 4; j++) {
          const t = MathX.clamp(s.stretchA * 3 - j + 1, 0, 1);
          if (t > 0) cell(p, j, 5.8 - i, a[i][0], C.teal, true, t);
        }
      }
      for (let j = 0; j < 4; j++) {
        cell(p, 5 + j, 5.8, b[0][j], C.orange, false, 1);
        for (let i = 1; i < 3; i++) {
          const t = MathX.clamp(s.stretchB * 2 - i + 1, 0, 1);
          if (t > 0) cell(p, 5 + j, 5.8 - i, b[0][j], C.orange, true, t);
        }
      }
      if (count > 0) {
        p.text('total · (3, 4)', 10, 7.4, { color: C.yellow });
        for (let n = 0; n < count; n++) { const i = Math.floor(n / 4), j = n % 4; cell(p, 10 + j, 5.8 - i, total[i][j], C.yellow, false, 1); }
        const i = Math.floor((count - 1) / 4), j = (count - 1) % 4;
        p.text('total[' + i + ', ' + j + '] = ' + a[i][0] + ' + ' + b[0][j] + ' = ' + total[i][j], 7, 2.4, { color: C.yellow, align: 'center', size: 13 });
      }
      if (s.stretchA > 0 || s.stretchB > 0) p.text('Dotted cells reuse values; NumPy does not copy the operands.', 7, 1, { color: C.dim, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'a.shape + b.shape', value: s => s.mode === 'fail' ? '(3,) + (4,)' : s.mode === 'flat' ? '(3, 1) + (4,)' : '(3, 1) + (1, 4)' },
      { label: 'total.shape', value: s => s.mode === 'fail' ? 'ValueError: incompatible shapes' : s.aligned ? '(3, 4)' : 'compare the axes first' },
      { label: 'result cells shown', value: s => s.mode === 'fail' ? 'no result' : Math.round(s.cells), digits: 0 },
      { label: 'total[i, j] = a[i, 0] + b[0, j]', value: s => s.mode === 'fail' || s.cells < 0.5 ? 'no result cell shown' : total[Math.floor((Math.round(s.cells) - 1) / 4)][(Math.round(s.cells) - 1) % 4], digits: 0 }
    ],
    steps: [
      { title: 'How can a column add to a row?', see: 'The teal column is a = [[10], [20], [30]], with shape (3, 1). The orange row is b = [[1, 2, 3, 4]], with shape (1, 4), exactly as in the lesson. What shape can their sum have?',
        say: 'I compare the shapes before adding the values.', enter(api) { reset(api, {}); } },
      { title: 'Line up the final axes', see: 'The shape table above the grids lines up the rightmost axes. Compare 1 with 4, then 3 with 1: each pair contains a singleton axis. The resulting shape is (3, 4); the teal and orange stored values stay fixed.',
        say: 'Starting at the right, equal lengths match, and a length of one can match the other length.', enter(api) { reset(api, { aligned: true }); } },
      { title: 'Reuse the column across columns', see: 'Dotted teal cells appear across the axis whose length was 1. Each stored value is now shown at 4 column positions, so the first teal row contains four tens. These are repeated uses in the picture; NumPy does not copy the operand to fill those cells.',
        say: 'The column index of a stays at zero wherever that entry is reused.', enter(api) { reset(api, { aligned: true }); api.animate({ stretchA: 1 }, 1800, 'inOut'); } },
      { title: 'Reuse the row down rows', see: 'Dotted orange cells appear below the stored row, across its singleton axis. Each orange value is used at 3 row positions while the teal uses stay fixed. Now both operands have a value for every position in shape (3, 4).',
        say: 'The row index of b stays at zero wherever that entry is reused.', enter(api) { reset(api, { aligned: true, stretchA: 1 }); api.animate({ stretchB: 1 }, 1400, 'inOut'); } },
      { title: 'Add matching positions', see: 'Yellow result cells appear in row order, each adding the teal and orange values at the same position. The first cell is 10 + 1 = 11 and the last is 30 + 4 = 34. The rule for every cell is total[i, j] = a[i, 0] + b[0, j].',
        say: 'One column value plus one row value gives each output entry.', enter(api) { reset(api, { aligned: true, stretchA: 1, stretchB: 1 }); api.animate({ cells: 12 }, 3000, 'inOut'); } },
      { title: 'Remove the singleton axis: failure', see: 'The teal values now have shape (3,), so they form a row, while the orange row has shape (4,). Their rightmost lengths are 3 and 4: unequal, with neither equal to 1. NumPy raises ValueError; there is no yellow result grid.',
        say: 'A vector of length three does not become a column unless I insert the column axis.', enter(api) { reset(api, { mode: 'fail', aligned: true }); } },
      { title: 'Restore the column: a valid sum', see: 'Restore a to shape (3, 1), and let b have shape (4,). Padding its missing leading axis with 1 restores the same yellow (3, 4) result. Broadcasting reuses an entry along a singleton axis; it does not change which values are added.',
        say: 'I align the trailing axes and reuse values only along singleton or missing leading axes.', enter(api) { reset(api, { mode: 'flat', aligned: true, stretchA: 1, stretchB: 1 }); api.animate({ cells: 12 }, 2400, 'inOut'); } }
    ],
    controls: [
      { key: 'cells', label: 'reveal result cells (row order)', min: 0, max: 12, step: 1, change(api) { api.set({ aligned: true, stretchA: 1, stretchB: 1 }); } },
      { key: 'mode', label: 'shape pair', type: 'choice', options: [['lesson', '(3, 1) + (1, 4): lesson arrays'], ['flat', '(3, 1) + (4,): missing leading axis'], ['fail', '(3,) + (4,): incompatible']], change(api) { api.set({ aligned: true, stretchA: 1, stretchB: 1, cells: api.state.mode === 'fail' ? 0 : 12 }); } }
    ],
    predict: [
      { q: 'With a = [[10], [20], [30]] and b = [[1, 2, 3, 4]], how many entries does a + b have?', answer: 12, tol: 0.005, digits: 0,
        explain: 'The trailing lengths 1 and 4 give 4; the leading lengths 3 and 1 give 3. The result has 3 × 4 = 12 entries.', reveal(api) { api.goto(4); } },
      { q: 'Using indices that start at 0, what is total[1, 2] for the lesson’s arrays?', answer: 23, tol: 0.005, digits: 0,
        explain: 'a[1, 0] = 20 and b[0, 2] = 3. Their sum is total[1, 2] = 20 + 3 = 23.', reveal(api) { reset(api, { aligned: true, stretchA: 1, stretchB: 1, cells: 7 }); } }
    ]
  });
})();
