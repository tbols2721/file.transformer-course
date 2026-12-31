/* NN11: the lesson's 3 by 2 table, affine parameters, and two running-state updates. */
(function () {
  'use strict';
  const C = Viz.colors, EPS = 0.00001, X1 = [[1, 4], [3, 2], [5, 9]], X2 = [[2, 0], [4, 4], [9, 2]];
  const gamma = [2, 0.5], beta = [1, -1], integer = (x, a, b) => MathX.clamp(Math.round(x), a, b);
  const base = { group: 'BN', peer: 5, stage: 0, outlines: false, buffers: false, updates: 0, evaluation: false };
  function enter(api, patch, target, ms) { api.set(Object.assign({}, base, patch)); if (target) api.animate(target, ms, 'inOut'); }
  function running(n) {
    let mean = [0, 0], variance = [1, 1];
    [X1, X2].slice(0, integer(n, 0, 2)).forEach(table => {
      const cols = [0, 1].map(j => table.map(row => row[j]));
      mean = mean.map((m, j) => 0.9 * m + 0.1 * MathX.mean(cols[j]));
      variance = variance.map((v, j) => 0.9 * v + 0.1 * MathX.variance(cols[j]) * 3 / 2);
    });
    return { mean, variance };
  }
  function data(s) {
    const table = X1.map(row => row.slice()); table[2][0] = s.peer;
    const run = running(s.updates), evalBN = s.evaluation && s.group === 'BN';
    const stats = (i, j) => {
      const g = s.group === 'BN' ? table.map(row => row[j]) : table[i];
      const mu = evalBN ? run.mean[j] : MathX.mean(g), v = evalBN ? run.variance[j] : MathX.variance(g);
      return { mu, v, scale: Math.sqrt(v + EPS) };
    };
    const t = MathX.clamp(s.stage, 0, 4), part = k => MathX.clamp(t - k, 0, 1);
    const output = table.map((row, i) => row.map((x, j) => {
      const z = stats(i, j), c = x - part(0) * z.mu, h = c / MathX.lerp(1, z.scale, part(1));
      return h * MathX.lerp(1, gamma[j], part(2)) + part(3) * beta[j];
    }));
    return { table, output, stats, run };
  }
  const fmt = x => Viz.fmt(x, 6).replace('-', '−'), pair = xs => xs.map(fmt).join(', ');
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: base,
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, X = u => b.xmin + u * w, Y = v => b.ymin + v * h;
      const updates = integer(s.updates, 0, 2), stage = integer(s.stage, 0, 4), d = data(Object.assign({}, s, { updates }));
      p.clear();
      if (s.buffers) {
        const x = n => X(0.16 + 0.34 * n), y = m => Y(0.2 + 0.61 * m);
        p.line(X(0.12), y(0), X(0.9), y(0), { color: C.dim, width: 1 });
        [0, 0.5, 1].forEach(m => { p.line(X(0.12), y(m), X(0.9), y(m), { color: C.grid, width: 1 }); p.text(String(m), X(0.1), y(m), { color: C.dim, align: 'right' }); });
        [C.teal, C.purple].forEach((color, j) => {
          p.path(Array.from({ length: updates + 1 }, (_, k) => [x(k), y(running(k).mean[j])]), { color, width: 3 });
          for (let k = 0; k <= updates; k++) p.dot(x(k), y(running(k).mean[j]), { color, r: j ? 4 : 7, ring: !j });
        });
        p.text('Running μ: feature 0', X(0.1), Y(0.94), { color: C.teal });
        p.text('feature 1', X(0.9), Y(0.94), { color: C.purple, align: 'right' });
        p.text('Accepted updates: 0 → 1 → 2', X(0.5), Y(0.11), { align: 'center', color: C.dim });
        p.text('μnew = 0.9 μold + 0.1 μbatch', X(0.5), Y(0.035), { align: 'center', color: C.yellow });
        return;
      }
      function table(values, left, color, title) {
        const cw = 0.18, ch = 0.17, bottom = 0.29;
        values.forEach((row, i) => row.forEach((v, j) => {
          const x = left + j * cw, y = bottom + (2 - i) * ch;
          p.rect(X(x), Y(y), cw * w, ch * h, { color: C.grid, fill: color, fillAlpha: 0.08, width: 1 });
          p.text(Viz.fmt(v, stage > 0 && color === C.yellow ? 3 : 1).replace('-', '−'), X(x + cw / 2), Y(y + ch / 2), { color: i === 2 && j === 0 && color === C.blue ? C.orange : color, align: 'center', size: 16 });
        }));
        if (s.outlines) {
          const groups = s.group === 'BN' ? 2 : 3;
          for (let g = 0; g < groups; g++) {
            const x = left + (s.group === 'BN' ? g * cw : 0), y = bottom + (s.group === 'LN' ? (2 - g) * ch : 0);
            p.rect(X(x + 0.006), Y(y + 0.006), (s.group === 'BN' ? cw - 0.012 : 2 * cw - 0.012) * w, (s.group === 'BN' ? 3 * ch - 0.012 : ch - 0.012) * h, { color: g === 0 ? C.yellow : C.dim, width: g === 0 ? 2.5 : 1 });
          }
        }
        p.text(title, X(left + cw), Y(0.87), { color, align: 'center' });
      }
      table(d.table, s.stage === 0 ? 0.32 : 0.08, C.blue, 'X · features 0, 1');
      if (s.stage > 0) table(d.output, 0.56, C.yellow, ['X', 'c = X − μ', 'h = c/s', 'γh', 'y = γh + β'][stage]);
      p.text('Rows: examples 0, 1, 2, from top to bottom', X(0.5), Y(0.96), { color: C.dim, align: 'center', size: 13 });
      p.text(s.outlines ? (s.group === 'BN' ? 'Column groups · yellow outline: feature 0' : 'Row groups · yellow outline: example 0') : 'Which entries should share a mean?', X(0.5), Y(0.2), { align: 'center', color: C.dim });
      p.text(s.evaluation && s.group === 'BN' ? 'Frozen running statistics · γ = 1, β = 0 here' : 'ε = 0.00001 · γ = (2, 0.5) · β = (1, −1)', X(0.5), Y(0.1), { align: 'center', color: C.dim, size: 13 });
    },
    readouts: [
      { label: 'selected group μ / v / s', value: s => { const z = data(s).stats(0, 0); return pair([z.mu, z.v, z.scale]); } },
      { label: 'displayed example 0 (yellow)', value: s => pair(data(s).output[0]) },
      { label: 'displayed selected group', value: s => { const d = data(s); return pair(s.group === 'BN' ? d.output.map(row => row[0]) : d.output[0]); } },
      { label: 'h₀₀ before changing another example (train)', value: s => { const z = data(Object.assign({}, s, { peer: 5, evaluation: false })).stats(0, 0); return (1 - z.mu) / z.scale; }, digits: 6 },
      { label: 'h₀₀ with current group and mode', value: s => { const z = data(s).stats(0, 0); return (1 - z.mu) / z.scale; }, digits: 6 },
      { label: 'running μ (fixed X1 then X2)', value: s => pair(running(s.updates).mean) },
      { label: 'running variance / count', value: s => pair(running(s.updates).variance) + ' / ' + integer(s.updates, 0, 2) },
      { label: 'statistic source', value: s => s.group === 'LN' ? 'own row; same in train and eval' : s.evaluation ? 'frozen running buffers' : 'current column' }
    ],
    steps: [
      { title: 'Which entries share a mean?', see: 'The blue table is X = [[1, 4], [3, 2], [5, 9]]. Rows are examples and columns are features; the orange entry belongs to another example. Which neighbours should influence the output of the top-left entry?', say: 'a normalisation needs a group before it can have a mean.', enter(api) { enter(api, {}); } },
      { title: 'Batch norm: centre each column', see: 'Each outline encloses a column; the yellow outline selects feature 0. Its mean is μ = 3, so subtracting it moves (1, 3, 5) to the yellow (−2, 0, 2). The other column uses its own mean.', say: 'batch norm compares the same feature across examples.', enter(api) { enter(api, { outlines: true }, { stage: 1 }, 1600); } },
      { title: 'Divide by the scale', see: 'The yellow entries contract from c to h = c/s. For the first column, v = 8/3 and s = √(v + 0.00001); epsilon is inside the root. The normalized variance is v/(v + ε), which is below 1 here.', say: 'divide each centred entry by the same scale within its group.', enter(api) { enter(api, { outlines: true, stage: 1 }, { stage: 2 }, 1600); } },
      { title: 'Multiply by gamma, then add beta', see: 'The yellow table first stretches by γ = (2, 0.5), then shifts by β = (1, −1). The first feature ends at y = (−1.449485, 1.000000, 3.449485), rounded to six places in the read-outs. Affine outputs need not have zero mean.', say: 'gamma supplies the learned gain and beta supplies the learned shift.', enter(api) { enter(api, { outlines: true, stage: 2 }, { stage: 4 }, 2600); } },
      { title: 'Change another example', see: 'Only the orange input moves from 5 to 50; the other inputs stay fixed. With column groups, the yellow normalized outputs of the unchanged examples move too. The read-outs compare h₀₀ before and after; this is dependence through shared statistics.', say: 'batch norm in training couples the examples in a column.', enter(api) { enter(api, { outlines: true, stage: 2 }, { peer: 50 }, 2400); } },
      { title: 'Layer norm changes the groups', see: 'The outlines now enclose rows, with the top row selected in yellow. Repeat the orange change from 5 to 50: only the bottom row’s outputs move. The unchanged row (1, 4) keeps its own mean 2.5 and its own normalized outputs.', say: 'layer norm uses only the features of the same example.', enter(api) { enter(api, { group: 'LN', outlines: true, stage: 2 }, { peer: 50 }, 2400); } },
      { title: 'Remember two accepted batches', see: 'The teal and purple curves are the stored means of features 0 and 1. Replay the lesson’s fixed X1 and X2 with momentum 0.1: keep 0.9 of old state and mix in 0.1 of each new observation. The variance buffer uses the corrected divisor-B-minus-one observation; the current training forward uses divisor B. These are two accepted updates, not extra updates caused by drawing.', say: 'running means and variances are remembered state, separate from gamma and beta.', enter(api) { enter(api, { buffers: true }, { updates: 2 }, 3000); } },
      { title: 'Evaluation uses the stored state', see: 'Return to X1 and use the stored μ = (0.77, 0.65) and variance (2.47, 2.38). For this comparison γ = 1 and β = 0, as in the lesson’s state example; the yellow table shows h. Changing the orange companion now leaves the first example unchanged and does not update the buffers. Training BN uses its column; evaluation BN uses frozen state; LN uses its own row.', say: 'evaluation reads the stored statistics without updating them.', enter(api) { enter(api, { outlines: true, stage: 2, updates: 2, evaluation: true }, { peer: 50 }, 2400); } }
    ],
    controls: [
      { key: 'peer', label: 'another example: X₂₀', min: 5, max: 50, step: 1, change(api) { api.set({ buffers: false, outlines: true, stage: 2 }); } },
      { key: 'group', label: 'which entries share statistics?', type: 'choice', options: [['BN', 'batch norm: columns'], ['LN', 'layer norm: rows']], change(api) { api.set({ buffers: false, outlines: true, stage: 2 }); } },
      { key: 'evaluation', label: 'use evaluation mode (BN buffers; LN unchanged)', type: 'check', change(api) { api.set({ buffers: false, outlines: true, stage: 2, updates: 2 }); } },
      { key: 'updates', label: 'replay fixed accepted updates', min: 0, max: 2, step: 1, change(api) { api.set({ buffers: true, evaluation: false, group: 'BN', stage: 0, peer: 5 }); } }
    ],
    predict: [
      { q: 'For the column (1, 3, 5), what is the variance v with divisor 3?', answer: 8 / 3, tol: 0.00001, digits: 6, explain: 'μ = (1 + 3 + 5)/3 = 3. v = ((−2)² + 0² + 2²)/3 = 8/3.', reveal(api) { enter(api, { outlines: true, stage: 2 }); } },
      { q: 'Start a running mean at 0; mix in 0.1 of batch means 3 and then 5. What is its value after both updates?', answer: 0.77, tol: 0.00001, digits: 2, explain: 'First 0.9 × 0 + 0.1 × 3 = 0.3. Then 0.9 × 0.3 + 0.1 × 5 = 0.77.', reveal(api) { enter(api, { buffers: true, updates: 2 }); } }
    ]
  });
})();
