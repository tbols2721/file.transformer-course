/* NN13: the lesson's two windows, then its receptive-field example 9. */
(function () {
  'use strict';
  const C = Viz.colors, row = [1, 2, 0, -1, 3, 1, 2], kernel = [2, -1, 1];
  const X = [[1, 2, 0, 1, 3], [0, 1, 2, 3, 1], [2, 0, 1, 1, 0], [1, 3, 0, 2, 2], [0, 1, 1, 0, 1]];
  const K = [[1, 0, -1], [0, 2, 0], [-1, 1, 0]], integer = (v, lo, hi) => MathX.clamp(Math.round(v), lo, hi);
  const num = v => String(v).replace(/-/g, '−');
  function lineData(s) {
    const pad = integer(s.pad, 0, 2), stride = integer(s.stride, 1, 3), k = s.reverse ? kernel.slice().reverse() : kernel;
    const x = Array(pad).fill(0).concat(row, Array(pad).fill(0)), starts = [];
    for (let i = 0; i + k.length <= x.length; i += stride) starts.push(i);
    const pos = integer(s.pos, 0, starts.length - 1), parts = k.map((v, a) => v * x[starts[pos] + a]);
    return { pad, stride, k, x, starts, pos, parts, y: starts.map(u => k.reduce((v, w, a) => v + w * x[u + a], 0)) };
  }
  function imageData(s) {
    const cell = integer(s.cell, 0, 8), u = Math.floor(cell / 3), v = cell % 3;
    const parts = K.map((r, a) => r.map((w, t) => w * X[u + a][v + t]));
    return { cell, u, v, parts, total: parts.flat().reduce((a, b) => a + b, 0) };
  }
  const initial = { mode: 'row', phase: 0, pos: 0, pad: 0, stride: 1, reverse: false, cell: 0, depth: 1 };
  function start(api, values, target) { api.set(Object.assign({}, initial, values)); if (target) api.animate(target, 2200, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: initial,
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin;
      const xx = x => b.xmin + x * W, yy = y => b.ymin + y * H;
      const text = (v, x, y, color = C.text, size = 14) => p.text(v, xx(x), yy(y), { color, size, align: 'center' });
      const box = (x, y, w, h, color, fill = 0.12) => p.rect(xx(x), yy(y), w * W, h * H, { color, fill: color, fillAlpha: fill, width: 1 });
      if (s.mode === 'row') {
        const d = lineData(s), cw = 0.86 / d.x.length, startX = 0.07 + d.starts[d.pos] * cw;
        text('x: blue inputs; grey zeros are padding', 0.5, 0.94, C.blue);
        d.x.forEach((v, i) => { const col = i < d.pad || i >= d.pad + row.length ? C.dim : C.blue;
          box(0.07 + i * cw, 0.73, cw, 0.12, col); text(num(v), 0.07 + (i + 0.5) * cw, 0.79, col); });
        text('k = (' + d.k.map(num).join(', ') + '); b = 0', 0.5, 0.64, C.orange);
        if (s.phase < 1) return;
        box(startX, 0.73, 3 * cw, 0.12, C.orange, 0.12);
        d.parts.forEach((v, a) => {
          const x = startX + (a + 0.5) * cw;
          p.arrow(xx(x), yy(0.72), xx(x), yy(0.58), { color: C.orange, width: 1 });
          text(num(d.k[a]) + '×' + num(d.x[d.starts[d.pos] + a]), x, 0.54, C.orange, 12);
          text('= ' + num(v), x, 0.47, C.yellow, 13);
        });
        text('sum = y[' + d.pos + '] = ' + num(d.y[d.pos]), 0.5, 0.36, C.yellow);
        const ow = 0.86 / d.y.length;
        d.y.forEach((v, i) => { const col = i === d.pos ? C.yellow : C.dim;
          box(0.07 + i * ow, 0.12, ow, 0.12, col);
          if (i <= d.pos || s.phase >= 2) text(num(v), 0.07 + (i + 0.5) * ow, 0.18, col);
          if (s.phase >= 2) text('start ' + num(d.starts[i] - d.pad), 0.07 + (i + 0.5) * ow, 0.29, C.dim, 11);
        });
        text('Lₒ = floor((7 + 2p − 3)/s) + 1 = ' + d.y.length, 0.5, 0.06, C.yellow, 13);
      } else if (s.mode === 'image') {
        const d = imageData(s), cw = 0.07, ch = 0.083;
        text('X: stored pixels', 0.245, 0.96, C.blue); text('K × window', 0.575, 0.96, C.orange); text('Y', 0.855, 0.96, C.yellow);
        X.forEach((r, i) => r.forEach((v, j) => { const active = i >= d.u && i < d.u + 3 && j >= d.v && j < d.v + 3;
          box(0.07 + j * cw, 0.84 - i * ch, cw, ch, active ? C.orange : C.blue);
          text(num(v), 0.07 + (j + 0.5) * cw, 0.84 + (0.5 - i) * ch, C.blue, 13);
        }));
        d.parts.forEach((r, a) => r.forEach((v, t) => { box(0.47 + t * cw, 0.84 - a * ch, cw, ch, C.orange);
          text(num(v), 0.47 + (t + 0.5) * cw, 0.84 + (0.5 - a) * ch, C.orange, 13); }));
        for (let i = 0; i < 9; i++) { const u = Math.floor(i / 3), v = i % 3, col = i === d.cell ? C.yellow : C.dim;
          box(0.75 + v * cw, 0.84 - u * ch, cw, ch, col);
          if (i <= d.cell) text(num(imageData({ cell: i }).total), 0.75 + (v + 0.5) * cw, 0.84 + (0.5 - u) * ch, col, 13);
        }
        text('Σ products = Y[' + d.u + ',' + d.v + '] = ' + num(d.total), 0.68, 0.54, C.yellow, 13);
        text('K rows: (1, 0, −1)  (0, 2, 0)  (−1, 1, 0)', 0.5, 0.43, C.orange, 13);
        if (s.phase >= 2) {
          box(0.08, 0.23, 0.84 * 9 / 225, 0.06, C.orange, 0.6); text('shared: 9 weights', 0.5, 0.32, C.orange);
          box(0.08, 0.10, 0.84, 0.06, C.dim, 0.25); text('dense: 25 × 9 = 225 weights (biases excluded)', 0.5, 0.20, C.dim, 12);
        }
      } else {
        const depth = integer(s.depth, 1, 2), inputs = depth === 1 ? [0, 1, 2] : [0, 1, 2, 4, 5, 6, 8, 9, 10];
        const ix = i => 0.08 + i * 0.084, mx = i => ix(2 * i + 1), mids = depth === 1 ? [0] : [0, 2, 4];
        text('Paths from stored inputs to the selected output', 0.5, 0.96, C.blue);
        mids.forEach(m => { for (let a = 0; a < 3; a++) p.line(xx(ix(2 * m + a)), yy(0.75), xx(mx(m)), yy(0.49), { color: C.orange, width: 1 });
          if (depth === 2) p.line(xx(mx(m)), yy(0.44), xx(0.5), yy(0.19), { color: C.orange, width: 2 }); });
        for (let i = 0; i < 11; i++) { const col = inputs.includes(i) ? C.blue : C.dim; box(ix(i) - 0.028, 0.75, 0.056, 0.10, col); text(String(i), ix(i), 0.80, col, 12); }
        for (let i = 0; i < 5; i++) { box(mx(i) - 0.028, 0.43, 0.056, 0.10, mids.includes(i) ? C.yellow : C.dim); text(String(i), mx(i), 0.48, C.text, 12); }
        text('layer 1: M = 3, s = 2', 0.5, 0.90, C.dim, 12);
        if (depth === 2) { box(0.47, 0.11, 0.06, 0.10, C.yellow); text('0', 0.5, 0.16, C.yellow); text('layer 2: M=3, s=1, d=2', 0.77, 0.16, C.dim, 11); }
        text(depth === 1 ? '(r, j, c) = (3, 2, 1)' : '(r, j, c) = (11, 2, 5); 9 inputs, holes at 3 and 7', 0.5, 0.06, C.yellow, 13);
      }
    },
    readouts: [
      { label: 'selected window / field', value: s => s.mode === 'row' ? 'u = ' + lineData(s).pos : s.mode === 'image' ? '(' + imageData(s).u + ', ' + imageData(s).v + ')' : 'layer ' + integer(s.depth, 1, 2) },
      { label: 'starts in stored coordinates (row)', value: s => lineData(s).starts.map(v => num(v - lineData(s).pad)).join(', ') },
      { label: 'Lₒ (row)', value: s => lineData(s).y.length, digits: 0 },
      { label: 'sum / receptive span r', value: s => s.mode === 'row' ? lineData(s).y[lineData(s).pos] : s.mode === 'image' ? imageData(s).total : integer(s.depth, 1, 2) === 1 ? 3 : 11, digits: 0 }
    ],
    steps: [
      { title: 'What changes when a window moves?', see: 'The blue row is x from the lesson. The orange list k holds the kernel weights; the bias is zero. How can the same short list produce an output at every legal position?', say: 'the window moves, while the kernel weights stay fixed.', enter(api) { start(api, {}); } },
      { title: 'Multiply, add, then slide', see: 'The orange border selects the inputs under k, and the orange expressions show the products. The yellow sum enters the selected output cell as the window moves right. At the last window, 6 − 1 + 2 = 7.', say: 'each output is the dot product of the window and the same kernel.', enter(api) { start(api, { phase: 1 }, { pos: 4 }); } },
      { title: 'Reversal changes the operation', see: 'The window returns to the start and k is reversed to (1, −1, 2). Its first output is now −1 instead of 0. The unreversed operation is cross-correlation, which the lesson’s convolution layer uses.', say: 'mathematical convolution reverses the kernel; cross correlation does not.', enter(api) { start(api, { phase: 1, reverse: true }); } },
      { title: 'Count the starts after padding and stride', see: 'Grey cells add a zero at each end; stride is now 2. The starts in stored coordinates are −1, 1, 3, 5, so Lₒ is 4. The yellow cell visits each output; the weights stay fixed.', say: 'count the legal window starts to get the output length.', enter(api) { start(api, { phase: 2, pad: 1, stride: 2 }, { pos: 3 }); } },
      { title: 'The same calculation on an image', see: 'The blue table is the lesson’s 5×5 image X; the orange window has 3×3 cells. The middle table holds the nine products with K, and the yellow cell holds their sum. At the top-left window, the row sums 1, 2, −2 give Y[0,0] = 1.', say: 'multiply each pixel by its kernel entry, then add the nine products.', enter(api) { start(api, { mode: 'image', phase: 1 }); } },
      { title: 'Reuse the weights at every position', see: 'The window visits all nine output positions and ends with Y[2,2] = 4. The orange bar counts 9 shared weights, including entries currently zero; the grey bar counts 225 dense weights between the same input and output sizes. Biases are excluded; one input channel and one output channel are shown.', say: 'nine weights serve every window; they are not nine new weights per output.', enter(api) { start(api, { mode: 'image', phase: 2 }, { cell: 8 }); } },
      { title: 'Follow one output back to its inputs', see: 'The blue cells are input positions in the lesson’s receptive-field example; orange lines are computational paths. With M = 3 and stride 2, the first yellow output reads inputs 0, 1, 2. Its span r is 3, its jump j is 2, and its centre c is 1.', say: 'the receptive field lists inputs with a path to the chosen output.', enter(api) { start(api, { mode: 'field', depth: 1 }); } },
      { title: 'A span can contain holes', see: 'The next layer reads intermediate outputs 0, 2, 4 because its dilation is 2. The blue input set is {0,1,2,4,5,6,8,9,10}; positions 3 and 7 have no path. Thus (r, j, c) = (11, 2, 5), although only 9 input positions are used.', say: 'the span is eleven, but the receptive field has only nine positions.', enter(api) { start(api, { mode: 'field', depth: 1 }, { depth: 2 }); } }
    ],
    controls: [
      { key: 'mode', label: 'picture', type: 'choice', options: [['row', 'input row'], ['image', 'image'], ['field', 'receptive field']], change(api) { api.set({ phase: 2 }); } },
      { key: 'pos', label: 'row output u (clamped to legal starts)', min: 0, max: 8, step: 1, change(api) { api.set({ mode: 'row', phase: 2 }); } },
      { key: 'pad', label: 'row padding p on each side', min: 0, max: 2, step: 1, change(api) { api.set({ mode: 'row', phase: 2 }); } },
      { key: 'stride', label: 'row stride s', min: 1, max: 3, step: 1, change(api) { api.set({ mode: 'row', phase: 2 }); } },
      { key: 'reverse', label: 'reverse the row kernel', type: 'check', change(api) { api.set({ mode: 'row', phase: 2 }); } },
      { key: 'cell', label: 'image output (row first, then column)', min: 0, max: 8, step: 1, change(api) { api.set({ mode: 'image', phase: 2 }); } },
      { key: 'depth', label: 'receptive-field layers', min: 1, max: 2, step: 1, change(api) { api.set({ mode: 'field' }); } }
    ],
    predict: [
      { q: 'For x = (1,2,0,−1,3,1,2), k = (2,−1,1), b = 0 and no padding, what is y[2] at stride 1?', answer: 4, tol: 0.01, digits: 0, explain: 'The window is (0,−1,3). Its dot product is 2×0 + (−1)×(−1) + 1×3 = 4.', reveal(api) { start(api, { phase: 1, pos: 2 }); } },
      { q: 'With L = 7, M = 3, padding 1 on each side and stride 2, how many outputs fit?', answer: 4, tol: 0.01, digits: 0, explain: 'The padded length is 9. Count floor((9 − 3)/2) + 1 = 4 starts.', reveal(api) { start(api, { phase: 2, pad: 1, stride: 2, pos: 3 }); } }
    ]
  });
})();
