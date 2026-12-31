/* DOC03: Q, K and V are the lesson's three-token example, with one-based row labels. */
(function () {
  'use strict';
  const C = Viz.colors, Q = [[1, 0], [0, 1], [1, 1]], K = [[1, 1], [2, 0], [0, 2]], V = [[1, 0], [0, 1], [2, 2]];
  const row = s => MathX.clamp(Math.round(s.row), 1, 3) - 1, fmt = x => MathX.fmt(x, 6);
  function attention(s) {
    const divisor = s.scaling ? MathX.lerp(1, Math.sqrt(2), s.mix) : 1;
    const S = Q.map((q, i) => K.map((k, j) => s.mask && j > i ? -Infinity : (q[0] * k[0] + q[1] * k[1]) / divisor));
    const A = S.map(scores => { const m = Math.max(...scores), e = scores.map(x => Math.exp(x - m)), z = e.reduce((a, b) => a + b, 0); return e.map(x => x / z); });
    const O = A.map(a => [0, 1].map(c => a.reduce((sum, w, j) => sum + w * V[j][c], 0)));
    return { S, A, O };
  }
  const base = { phase: 0, row: 1, mask: false, scaling: false, mix: 1, filled: 0, blend: 1, length: 1 };
  function enter(api, extra) { api.set(Object.assign({}, base, extra)); }
  Viz.page({
    view: { xmin: 0, xmax: 10, ymin: 0, ymax: 6, equal: true, margin: 0 }, state: Object.assign({}, base),
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin, X = u => b.xmin + u * W, Y = v => b.ymin + v * H;
      const r = MathX.clamp(Math.round(s.row), 1, 3) - 1, filled = MathX.clamp(Math.round(s.filled), 0, 9), a = attention(s);
      const cw = W * 0.115, ch = H * 0.105;
      ['scores S', 'weights A'].forEach((label, table) => {
        if (table && s.phase < 3) return;
        const x0 = X(table ? 0.57 : 0.08);
        p.text(label + ' · row ' + (r + 1), x0 + 1.5 * cw, Y(0.92), { color: table ? C.teal : C.blue, align: 'center' });
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
          const y = Y(0.83) - (i + 1) * ch, x = x0 + j * cw, value = table ? a.A[i][j] : a.S[i][j], ready = i * 3 + j < filled;
          const masked = s.mask && j > i, color = table ? C.teal : C.blue;
          p.rect(x, y, cw, ch, { color: i === r ? C.yellow : C.dim, width: i === r ? 2 : 0.8, fill: color,
            fillAlpha: ready && !masked ? (table ? value * s.blend : value / 3) * 0.8 : 0 });
          if (masked) p.line(x, y, x + cw, y + ch, { color: C.dim, width: 1 });
          // Only the selected row has cell text; the other rows keep the shading and their exact sums below.
          if (i === r && ready) p.text(masked && !table ? '−∞' : MathX.fmt(value, 3), x + cw / 2, y + ch / 2, { align: 'center', size: 13, color: masked ? C.dim : color });
        }
      });
      if (s.phase < 4) return;
      // Equal world scales keep the value-vector geometry true at both window shapes.
      const unit = Math.min(W * 0.16, H * 0.15), ox = X(0.42), oy = Y(0.12), point = v => [ox + unit * v[0], oy + unit * v[1]];
      const pts = V.map(point);
      p.path(pts, { close: true, color: C.dim, width: 1, dash: [3, 4] });
      V.forEach((v, j) => { const [x, y] = pts[j]; p.dot(x, y, { color: C.dim, r: 3 }); p.arrow(ox, oy, x, y, { color: C.teal, alpha: a.A[r][j], width: 4 }); });
      const [x, y] = point(a.O[r].map(v => v * s.length));
      p.arrow(ox, oy, x, y, { color: C.yellow, width: 3 });
      p.dot(x, y, { color: C.yellow, r: 4 });
      p.dot(ox, oy, { color: C.dim, r: 3 });
    },
    readouts: [
      { label: 'Q rows', value: () => '(1,0); (0,1); (1,1)' },
      { label: 'K rows', value: () => '(1,1); (2,0); (0,2)' },
      { label: 'selected score row', value: s => attention(s).S[row(s)].map(x => isFinite(x) ? fmt(x) : '−∞').join(', ') },
      { label: 'selected weight row', value: s => s.phase >= 3 ? attention(s).A[row(s)].map(fmt).join(', ') : 'apply softmax next' },
      { label: 'row sums of A', value: s => s.phase >= 3 ? attention(s).A.map(a => fmt(a.reduce((t, x) => t + x, 0))).join(', ') : 'hidden' },
      { label: 'V tips: right, up, diagonal', value: () => '(1,0); (0,1); (2,2)' },
      { label: 'output O for selected row', value: s => s.phase >= 4 ? attention(s).O[row(s)].map(fmt).join(', ') : 'hidden' },
      { label: 'shifted inputs → targets (token IDs)', value: s => s.phase === 5 ? '[0,2,4] → [2,4,1]; 0 is BOS' : 'see the final step' }
    ],
    steps: [
      { title: 'How does a query choose values?', see: 'The empty blue grid will hold one score for each query and key. Rows are queries, columns are keys, in token order; the yellow outline selects a query row. How can these scores become an average of value vectors?',
        say: 'each query scores every key before it reads the values.', enter(api) { enter(api, {}); } },
      { title: 'Fill the dot products', see: 'The blue grid fills with qᵢ dotted with kⱼ, using Q and K printed below. Query 1 has scores (1,2,0); selected-row entries are printed, and other entries are shaded. The grid is not symmetric.',
        say: 'multiply matching coordinates and add to get each score.', enter(api) { enter(api, { phase: 1 }); api.animate({ filled: 9 }, 1800, 'inOut'); } },
      { title: 'Shrink by the key width', see: 'The same scores shrink as the divisor moves to √2, because each key has 2 coordinates. The final selected row reads 0.707, 1.414, 0.000 on the grid. The order stays the same, but the gaps shrink.',
        say: 'divide each dot product by the square root of the key width.', enter(api) { enter(api, { phase: 2, filled: 9, scaling: true, mix: 0 }); api.animate({ mix: 1 }, 1400, 'inOut'); } },
      { title: 'Normalize each row separately', see: 'The teal grid is A, the row-wise softmax of the blue scores. Brighter teal means greater weight; every row sums to 1 before display rounding. The yellow outline marks the same query in both grids.',
        say: 'softmax gives nonnegative weights whose sum within each row is one.', enter(api) { enter(api, { phase: 3, filled: 9, scaling: true, blend: 0 }); api.animate({ blend: 1 }, 900, 'inOut'); } },
      { title: 'Read the weighted average', see: 'The teal arrows below are v₁ = (1,0), v₂ = (0,1), and v₃ = (2,2), with opacity equal to the selected weights. The yellow output grows to their weighted average; its endpoint lies inside the grey triangle joining the value tips. For query 1 the output is (0.564054, 0.856034) to the printed precision.',
        say: 'multiply each value by its weight, then add the vectors.', enter(api) { enter(api, { phase: 4, filled: 9, scaling: true, length: 0 }); api.animate({ length: 1 }, 1200, 'inOut'); } },
      { title: 'Remove the scaling', see: 'The scaling switch is now off, with Q, K and V unchanged. Query 1 puts 0.665241 on its largest score, compared with 0.575975 when scaled. The yellow output moves toward that value; scaling changes the weights, not just the score labels.',
        say: 'larger score gaps make this softmax more concentrated.', enter(api) { enter(api, { phase: 4, filled: 9 }); } },
      { title: 'Remove future connections before softmax', see: 'Scaling is back on and the causal mask replaces future scores by −∞. Crossed cells have weight exactly 0, so their teal arrows disappear. Query 1 keeps only v₁ and returns (1,0); select query 2 to watch it average only the first two values.',
        say: 'a forbidden score becomes minus infinity before softmax, giving zero weight.', enter(api) { enter(api, { phase: 4, filled: 9, scaling: true, mask: true }); } },
      { title: 'The last row still sees the whole prefix', see: 'Query 3 has equal scores, so its output is (1,1), the average of all the values. The mask keeps the current position too: decoder targets (2,4,1) therefore need inputs (0,2,4), with 0 as BOS, as printed below. Equation (1) is O = AV with A = softmax(S); masking and right shifting solve different dependencies.',
        say: 'attention averages the allowed values, and right shifting keeps the current target out of its own input.', enter(api) { enter(api, { phase: 5, filled: 9, scaling: true, mask: true, row: 3 }); } }
    ],
    controls: [
      { key: 'row', label: 'query row', min: 1, max: 3, step: 1, change(api) { api.set({ phase: 4, filled: 9, blend: 1, length: 1 }); } },
      { key: 'mask', label: 'causal mask: keep j ≤ i', type: 'check', change(api) { api.set({ phase: 4, filled: 9, blend: 1, length: 1 }); } },
      { key: 'scaling', label: 'divide scores by √dₖ', type: 'check', change(api) { api.set({ phase: 4, filled: 9, mix: 1, blend: 1, length: 1 }); } }
    ],
    predict: [
      { q: 'Query 3 gives equal scores to all 3 values. What is the first coordinate of its output?', answer: 1, tol: 0.001, digits: 0,
        explain: '(1 + 0 + 2)/3 = 1, since each weight is 1/3.', reveal(api) { enter(api, { phase: 4, filled: 9, scaling: true, row: 3 }); } },
      { q: 'With the causal mask, what weight does query 1 give to key 3?', answer: 0, tol: 0.000001, digits: 0,
        explain: 'Position 3 is later than 1. Its score is −∞, so its exponential and its normalized weight are 0.', reveal(api) { enter(api, { phase: 4, filled: 9, scaling: true, mask: true }); } }
    ]
  });
})();
