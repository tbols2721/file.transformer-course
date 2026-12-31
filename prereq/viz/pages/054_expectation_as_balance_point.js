/* Lesson 054: one weighted-sum operation on values, transformed values, and conditional means. */
(function () {
  'use strict';
  const C = Viz.colors, values = [0, 2, 4, 8], table = [[2, 1, 0], [1, 2, 1], [0, 1, 2]];
  const total = xs => xs.reduce((a, b) => a + b, 0), weighted = (xs, ps) => total(xs.map((x, i) => x * ps[i]));
  const px = table.map(row => total(row) / 10), laws = table.map(row => row.map(v => v / total(row)));
  const means = laws.map(row => weighted([0, 1, 2], row)), tower = weighted(means, px);
  const weights = s => { const q = MathX.clamp(s.q, 0, 1); return [(1 - q) / 6, (1 - q) / 2, (1 - q) / 3, q]; };
  const g = (s, x) => s.g === 'distance' ? (x - 4) ** 2 : x * x;
  const mean = s => weighted(values, weights(s)), eg = s => weighted(values.map(x => g(s, x)), weights(s));
  const rowIndex = s => MathX.clamp(Math.round(s.row), 0, table.length - 1);
  const termCount = s => MathX.clamp(Math.round(s.terms), 0, values.length);
  const base = { mode: 'bare', q: 0.25, terms: 0, reveal: 0, g: 'square', row: 0 };
  function enter(api, v) { api.set(Object.assign({}, base, v)); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: Object.assign({}, base),
    draw(p, s) {
      const b = p.bounds(), X = u => b.xmin + u * (b.xmax - b.xmin), Y = v => b.ymin + v * (b.ymax - b.ymin);
      const text = (str, x, y, o) => p.text(str, X(x), Y(y), o), t = MathX.clamp(s.reveal, 0, 1);
      const line = (x, y, xx, yy, col, o) => p.line(X(x), Y(y), X(xx), Y(yy), Object.assign({ color: col }, o));
      const bar = (x, y, mass, scale, col) => { if (mass > 0) p.rect(X(x - 0.022), Y(y), X(0.044) - X(0), Y(scale * mass) - Y(0), { color: col, fill: col, fillAlpha: 0.45 }); };
      const pivot = (x, y, alpha = 1) => p.path([[X(x), Y(y)], [X(x - 0.014), Y(y - 0.035)], [X(x + 0.014), Y(y - 0.035)]], { close: true, color: C.yellow, fill: C.yellow, alpha, fillAlpha: alpha });
      p.clear();
      if (s.mode === 'function') {
        const xx = x => 0.12 + 0.76 * x / 8, yy = y => 0.15 + 0.67 * y / (s.g === 'square' ? 64 : 16);
        line(0.12, 0.15, 0.91, 0.15, C.dim); line(0.12, 0.15, 0.12, 0.85, C.dim);
        p.path(MathX.linspace(0, 8, 120).map(x => [X(xx(x)), Y(yy(g(s, x)))]), { color: C.blue });
        values.forEach((x, i) => { if (weights(s)[i] > 0) p.dot(X(xx(x)), Y(yy(t * g(s, x))), { color: C.blue, r: 16 * Math.sqrt(weights(s)[i]) }); });
        line(0.12, yy(eg(s)), 0.89, yy(eg(s)), C.teal, { dash: [5, 4] });
        p.dot(X(xx(mean(s))), Y(yy(g(s, mean(s)))), { color: C.orange, r: 5 });
        line(xx(mean(s)), 0.15, xx(mean(s)), yy(g(s, mean(s))), C.orange, { width: 1, dash: [3, 3] });
        text(s.g === 'square' ? 'g(x) = x²' : 'g(x) = (x − 4)²', 0.12, 0.95, { color: C.blue });
        text('teal: E[g(X)] · orange: g(E[X])', 0.12, 0.90, { color: C.dim, size: 11 });
        values.forEach(x => text(String(x), xx(x), 0.08, { align: 'center', size: 12 }));
        text(s.g === 'square' ? '64' : '16', 0.10, 0.82, { align: 'right', size: 12 });
      } else if (s.mode === 'rows') {
        text('Each row has its own balance point m(x)', 0.08, 0.95, { size: 13 });
        const xx = y => 0.20 + 0.60 * y / 2;
        laws.forEach((law, i) => {
          const y = 0.74 - i * 0.25;
          line(0.17, y, 0.86, y, C.dim); law.forEach((mass, j) => bar(xx(j), y, mass, 0.20, C.blue));
          pivot(xx(means[i]), y); text('X = ' + i, 0.06, y + 0.08, { size: 12 });
          text(['m(0) = 1/3', 'm(1) = 1', 'm(2) = 5/3'][i], 0.88, y - 0.065, { align: 'right', color: C.yellow, size: 12 });
        });
        [0, 1, 2].forEach(y => text(String(y), xx(y), 0.07, { align: 'center', size: 12 }));
      } else if (s.mode === 'conditional') {
        const r = rowIndex(s), xx = y => 0.12 + 0.76 * y / 2;
        text('Joint law: entries are tenths; columns Y = 0, 1, 2', 0.07, 0.95, { size: 12 });
        table.forEach((row, i) => text('X = ' + i + ':  (' + row.join(', ') + ')/10', 0.10, 0.87 - i * 0.065, { color: i === r ? C.yellow : C.dim, mono: true, size: 12 }));
        line(0.08, 0.22, 0.93, 0.22, C.dim);
        laws[r].forEach((mass, j) => { bar(xx(j), 0.22, mass, 0.58, C.blue); text(String(j), xx(j), 0.14, { align: 'center', size: 12 }); });
        pivot(xx(means[r]), 0.22); text('m(' + r + ') = ' + Viz.fmt(means[r], 6), 0.50, 0.06, { color: C.yellow, align: 'center', size: 12 });
      } else if (s.mode === 'tower') {
        const xx = y => 0.12 + 0.76 * y / 2;
        text('E[Y | X] = m(X): weight each mean by p_X(x)', 0.07, 0.95, { size: 12 });
        line(0.08, 0.25, 0.93, 0.25, C.dim);
        means.forEach((m, i) => {
          const y = MathX.lerp(0.66 - i * 0.21, 0.25, t);
          bar(xx(m), y, px[i], 0.60, C.blue);
          text(['1/3', '1', '5/3'][i], xx(m), y - 0.07, { align: 'center', size: 12 });
          text(['3/10', '4/10', '3/10'][i], xx(m), y + 0.60 * px[i] + 0.04, { align: 'center', color: C.blue, size: 12 });
        });
        pivot(xx(tower), 0.25); text('E[m(X)] = E[Y] = 1', 0.50, 0.07, { align: 'center', color: C.yellow });
      } else {
        const xx = x => 0.12 + 0.76 * x / 8, ps = weights(s), n = termCount(s), scale = 0.60 / Math.max(...ps);
        text('Height ∝ probability; position = seconds', 0.06, 0.95, { size: 12 });
        line(0.08, 0.25, 0.93, 0.25, C.dim);
        values.forEach((x, i) => {
          bar(xx(x), 0.25, ps[i], scale, C.blue); text(String(x), xx(x), 0.16, { align: 'center', size: 12 });
          if (s.mode === 'terms' && i < n) text(Viz.fmt(x * ps[i], 2), xx(x), 0.25 + scale * ps[i] + 0.05, { color: C.yellow, align: 'center', size: 12 });
        });
        if (s.mode === 'balance') { pivot(xx(mean(s)), 0.25, t); text('E[X] = ' + Viz.fmt(mean(s), 6), 0.50, 0.07, { color: C.yellow, align: 'center' }); }
      }
    },
    readouts: [
      { label: 'four-outcome weights at 0, 2, 4, 8', value: s => weights(s).map(p => Viz.fmt(p, 6)).join(', ') },
      { label: 'sum of highlighted terms (seconds)', value: s => total(values.slice(0, termCount(s)).map((x, i) => x * weights(s)[i])), digits: 6 },
      { label: 'E[X] (four-outcome model; seconds)', value: mean, digits: 6 },
      { label: 'E[g(X)] / g(E[X]) (square seconds)', value: s => Viz.fmt(eg(s), 6) + ' / ' + Viz.fmt(g(s, mean(s)), 6) },
      { label: 'tenths table: p(Y | X = selected row)', value: s => laws[rowIndex(s)].map(v => Viz.fmt(v, 6)).join(', ') },
      { label: 'tenths table: m(0), m(1), m(2)', value: () => means.map(v => Viz.fmt(v, 6)).join(', ') },
      { label: 'tenths table: E[m(X)] = E[Y]', value: () => tower, digits: 6 }
    ],
    steps: [
      { title: 'Where would these weights balance?', see: 'The blue blocks stand at the lesson’s values 0, 2, 4 and 8 seconds. Their heights are the probabilities 1/8, 3/8, 1/4 and 1/4, and the grey beam is the value axis. Where should a support go to balance the weighted values?', say: 'the mean is a balance point of values weighted by probability.', enter(api) { enter(api, {}); } },
      { title: 'Add one weighted term at a time', see: 'Yellow labels add each value times its blue weight. The products are 0, 3/4, 1 and 2 seconds, which total 15/4 seconds. The running read-out adds only the highlighted terms.', say: 'multiply each value by its probability, then add the products.', enter(api) { enter(api, { mode: 'terms' }); api.animate({ terms: 4 }, 3200, 'inOut'); } },
      { title: 'The support is the expectation', see: 'The yellow support appears at E[X] = 3.750000 seconds. Weighted distances to the left and right cancel there. No possible value equals this mean; it is not a promised next observation.', say: 'the expectation is fifteen quarters of a second, even though no outcome has that value.', enter(api) { enter(api, { mode: 'balance', terms: 4 }); api.animate({ reveal: 1 }, 900, 'inOut'); } },
      { title: 'Move probability toward the far value', see: 'Increase the weight at 8 while keeping the other weights in the ratio 1:3:2; all weights still sum to one. The blue block grows relative to the others and the yellow balance point moves right. All block heights rescale together to keep the tallest in view; the read-outs give the probabilities. The slider changes this model; Next restores the lesson’s weights.', say: 'changing a weight changes the expectation, even when the possible values stay fixed.', enter(api) { enter(api, { mode: 'balance', terms: 4, reveal: 1 }); api.animate({ q: 0.5 }, 1800, 'inOut'); } },
      { title: 'Square before or after averaging?', see: 'Restore the lesson’s weights and lift the blue points onto the blue curve g(x) = x²; dot area represents probability. The teal height is E[g(X)] = 21.500000, while the orange point has height g(E[X]) = 14.062500, both in square seconds. Averaging the heights and evaluating the curve at the average give different answers. The function choice also shows the lesson’s squared distance from 4.', say: 'the mean of the squares is not the square of the mean.', enter(api) { enter(api, { mode: 'function', terms: 4 }); api.animate({ reveal: 1 }, 1700, 'inOut'); } },
      { title: 'Condition on a row of the joint table', see: 'Switch to the lesson’s joint table in tenths; its X is a new variable. The selected yellow row X = 0 has total 3/10, so divide its cells by 3/10 to get the blue conditional weights 2/3, 1/3 and 0 on Y = 0, 1 and 2. The yellow support is m(0) = E[Y | X = 0] = 1/3. Choose another row to repeat the calculation.', say: 'a conditional mean is a weighted mean after selecting a row and normalizing its weights.', enter(api) { enter(api, { mode: 'conditional', reveal: 1 }); } },
      { title: 'The row means form a function', see: 'Each grey beam shows a conditional law with blue weights and a yellow mean. The means are m(0) = 1/3, m(1) = 1 and m(2) = 5/3. This table of means is a function m; the random variable E[Y | X] is m applied to X.', say: 'the conditional expectation of Y given X is the random variable m of X.', enter(api) { enter(api, { mode: 'rows', reveal: 1 }); } },
      { title: 'Balance the conditional means', see: 'Replace each row by its mean and place blue weights 3/10, 4/10 and 3/10 at those means. Their yellow balance point is (1/3)(3/10) + 1(4/10) + (5/3)(3/10) = 1. This is the tower identity E[E[Y | X]] = E[Y].', say: 'average the conditional means with the row probabilities, and recover the overall mean.', enter(api) { enter(api, { mode: 'tower' }); api.animate({ reveal: 1 }, 1900, 'inOut'); } }
    ],
    controls: [
      { key: 'q', label: 'weight at 8 (others stay in ratio 1:3:2)', min: 0, max: 1, step: 0.01, change(api) { api.set({ mode: api.state.mode === 'function' ? 'function' : 'balance', terms: 4, reveal: 1 }); } },
      { key: 'g', label: 'function g (restores the function picture)', type: 'choice', options: [['square', 'x²'], ['distance', '(x − 4)²']], change(api) { api.set({ mode: 'function', terms: 4, reveal: 1 }); } },
      { key: 'row', label: 'conditioning row X (opens the joint table)', min: 0, max: 2, step: 1, change(api) { api.set({ mode: 'conditional', reveal: 1 }); } }
    ],
    predict: [
      { q: 'At the lesson’s weights 1/8, 3/8, 1/4, 1/4 on values 0, 2, 4, 8, what is E[X] in seconds?', answer: 15 / 4, tol: 0.0005, digits: 6,
        explain: '0×1/8 + 2×3/8 + 4×1/4 + 8×1/4 = 0 + 3/4 + 1 + 2 = 15/4.', reveal(api) { api.goto(2); } },
      { q: 'In the tenths table, X = 2 has cells 0, 1/10, 2/10 at Y = 0, 1, 2. What is E[Y | X = 2] as a decimal?', answer: means[2], tol: 0.0005, digits: 6,
        explain: 'The row total is 3/10. The weighted numerator is 0 + 1/10 + 4/10 = 5/10, so the conditional mean is (5/10)/(3/10) = 5/3.', reveal(api) { enter(api, { mode: 'conditional', row: 2, reveal: 1 }); } }
    ]
  });
})();
