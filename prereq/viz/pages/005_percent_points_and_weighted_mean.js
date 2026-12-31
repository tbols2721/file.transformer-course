/* Lesson 005: the denominator determines what a percentage or a mean answers. */
(function () {
  'use strict';
  const C = Viz.colors, sizes = [32, 32, 6];
  const base = { mode: 'grid', percent: 0, after: 75, relative: false, means: false, equal: 0 };
  const start = (api, values) => api.set(Object.assign({}, base, values));
  const count = s => MathX.clamp(Math.round(s.percent), 0, 100);
  const rates = s => [MathX.lerp(0.75, 0.5, s.equal), MathX.lerp(0.75, 0.5, s.equal), 0.5 * s.equal];
  const correct = s => rates(s).reduce((n, r, i) => n + r * sizes[i], 0);
  Viz.page({
    view: { xmin: 0, xmax: 10, ymin: 0, ymax: 10, equal: true, margin: 28 },
    state: base,
    draw(p, s) {
      p.clear();
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      const X = t => b.xmin + t * w, Y = t => b.ymin + t * h;
      if (s.mode === 'grid') {
        const side = 0.76 * Math.min(w, h), cell = side / 10, x0 = X(0.5) - side / 2, y0 = Y(0.5) - side / 2;
        const n = MathX.clamp(Math.round(s.percent), 0, 100); // animated counts include fractions
        for (let i = 0; i < 100; i++) p.rect(x0 + i % 10 * cell, y0 + (9 - Math.floor(i / 10)) * cell, cell, cell,
          { color: C.dim, width: 0.6, fill: i < n ? C.blue : C.panel, fillAlpha: i < n ? 0.8 : 1 });
        p.text(n + ' / 100 = ' + n + '%', X(0.5), Y(0.94), { color: C.blue, align: 'center' });
        p.text('one cell = one hundredth', X(0.5), Y(0.06), { color: C.dim, align: 'center' });
        return;
      }
      const x0 = X(0.1), x1 = X(0.9), y0 = Y(0.17), height = 0.67 * h;
      const y = r => y0 + r * height;
      p.line(x0, y0, x1, y0, { color: C.dim, width: 1 });
      p.text('100%', x0, y(1), { color: C.dim, align: 'right', dx: -6, size: 12 });
      p.text('0%', x0, y0, { color: C.dim, align: 'right', dx: -6, size: 12 });
      if (s.mode === 'change') {
        const bar = 0.24 * w, a = X(0.16), z = X(0.60), r = s.after / 100;
        [[a, 0.6, C.teal, 'before'], [z, r, C.orange, 'after']].forEach(([x, v, color, label]) => {
          p.rect(x, y0, bar, height, { color: C.dim, width: 1 });
          p.rect(x, y0, bar, height * v, { color, fill: color, fillAlpha: 0.5, width: 1 });
          p.text(label, x + bar / 2, y0, { color, align: 'center', dy: 20 });
        });
        p.line(a + bar, y(0.6), z, y(0.6), { color: C.dim, dash: [4, 4] });
        p.line(a + bar, y(r), z, y(r), { color: C.dim, dash: [4, 4] });
        p.arrow(X(0.5), y(0.6), X(0.5), y(r), { color: C.yellow, width: 3 });
        p.text('gap = ' + Viz.fmt(s.after - 60, 1).replace('-', '−') + ' points', X(0.5), Y(0.94), { color: C.yellow, align: 'center' });
        p.text(s.relative ? 'relative change = gap / 60 × 100%' : 'same whole; subtract the heights', X(0.5), Y(0.05), { color: C.dim, align: 'center', size: 13 });
      } else {
        let left = x0;
        rates(s).forEach((r, i) => {
          const width = (x1 - x0) * sizes[i] / 70, color = [C.teal, C.orange, C.purple][i];
          p.rect(left, y0, width, height, { color, width: 1 });
          p.rect(left, y0, width, height * r, { color, fill: color, fillAlpha: 0.42, width: 1 });
          p.text(String(sizes[i]), left + width / 2, y0, { color, align: 'center', dy: 20, size: 12 });
          left += width;
        });
        p.text('width: examples · height: accuracy', X(0.5), Y(0.94), { color: C.dim, align: 'center', size: 13 });
        if (s.means) {
          p.line(x0, y(MathX.mean(rates(s))), x1, y(MathX.mean(rates(s))), { color: C.dim, width: 5, dash: [7, 5] });
          p.line(x0, y(correct(s) / 70), x1, y(correct(s) / 70), { color: C.yellow, width: 2 });
        }
        p.text(s.means ? 'yellow: pooled · dashed: batch mean' : 'shaded area counts correct answers', X(0.5), Y(0.05), { color: C.dim, align: 'center', size: 13 });
      }
    },
    readouts: [
      { label: 'share / before accuracy', value: s => s.mode === 'grid' ? count(s) + '/100' : s.mode === 'change' ? '60%' : 'widths: 32, 32, 6' },
      { label: 'after / correct answers', value: s => s.mode === 'grid' ? count(s) + '%' : s.mode === 'change' ? Viz.fmt(s.after, 1) + '%' : Viz.fmt(correct(s), 2) + ' / 70' },
      { label: 'change / pooled accuracy', value: s => s.mode === 'change' ? Viz.fmt(s.after - 60, 1) + ' points' : s.mode === 'batches' && s.means ? Viz.fmt(100 * correct(s) / 70, 2) + '%' : '—' },
      { label: 'relative change / batch mean', value: s => s.mode === 'change' && s.relative ? Viz.fmt((s.after - 60) / 60 * 100, 2) + '%' : s.mode === 'batches' && s.means ? Viz.fmt(100 * MathX.mean(rates(s)), 2) + '%' : '—' }
    ],
    steps: [
      { title: 'What is the whole?', see: 'The grey grid has 10 rows and 10 columns: 100 cells make one whole. How many cells should turn blue for 18 correct answers out of 24?',
        say: 'A percentage counts hundredths of a named whole.', enter(api) { start(api, {}); } },
      { title: 'Count hundredths', see: 'Blue spreads across 75 of the 100 cells. The share 18/24 equals 3/4, so it fills three quarters of this whole. The grid shows the share, not the original number of questions.',
        say: 'Eighteen out of twenty four is seventy five percent.', enter(api) { start(api, {}); api.animate({ percent: 75 }, 1800, 'inOut'); } },
      { title: 'Compare two heights', see: 'Teal marks the before accuracy, 60%, and orange marks the after accuracy as it rises to 75%. The grey outlines each stand for the whole set of questions. The yellow gap finishes at 15 percentage points.',
        say: 'Seventy five minus sixty is fifteen percentage points.', enter(api) { start(api, { mode: 'change', after: 60 }); api.animate({ after: 75 }, 1600, 'inOut'); } },
      { title: 'Divide the gap by the starting height', see: 'The bars stay at 60% and 75%. The yellow gap is still 15 percentage points, but 15/60 = 1/4 gives a relative increase of 25%. Subtracting and dividing answer different questions.',
        say: 'The increase is twenty five percent of the starting accuracy.', enter(api) { start(api, { mode: 'change', relative: true }); } },
      { title: 'Give each batch its real width', see: 'The teal, orange and purple bars have widths 32, 32 and 6 examples. Their shaded heights are 75%, 75% and 0%, so their shaded areas count 24, 24 and 0 correct answers. The empty purple bar still contributes its full width to the total of 70 examples.',
        say: 'Width times accuracy counts the correct answers in a batch.', enter(api) { start(api, { mode: 'batches' }); } },
      { title: 'Averaging batches loses their widths', see: 'The yellow pooled height is total shaded area divided by total width: 48/70 = 24/35, or 68.57% rounded to two decimals. The grey dashed mean of batch accuracies is 50.00%; it gives the narrow purple batch as much weight as each wide batch. The two lines answer different questions.',
        say: 'Accuracy over examples is total correct divided by total examples.', enter(api) { start(api, { mode: 'batches', means: true }); } },
      { title: 'Unequal sizes can still agree', see: 'Keep the widths fixed while all three accuracies move to 50%. The correct counts finish at 16, 16 and 3, so the yellow pooled line and the grey dashed batch mean meet at 50.00%. Equal accuracies make the means agree even with unequal batch sizes.',
        say: 'The weighted mean is the sum of weight times value, divided by the sum of weights.', enter(api) { start(api, { mode: 'batches', means: true }); api.animate({ equal: 1 }, 2200, 'inOut'); } }
    ],
    controls: [
      { key: 'percent', label: 'blue cells out of 100', min: 0, max: 100, step: 1, change(api) { api.set({ mode: 'grid' }); } },
      { key: 'after', label: 'after accuracy (%) — before stays 60%', min: 0, max: 100, step: 1, change(api) { api.set({ mode: 'change', relative: true }); } },
      { key: 'equal', label: 'batches with equal accuracies', type: 'check', change(api) { api.set({ mode: 'batches', means: true, equal: Number(api.state.equal) }); } }
    ],
    predict: [
      { q: 'Before comparing the bars: accuracy goes from 60% to 75%. What is its relative increase, in percent?', answer: 25, tol: 0.005, digits: 2,
        explain: '(75 − 60)/60 × 100 = 15/60 × 100 = 25%.', reveal(api) { start(api, { mode: 'change', relative: true }); } },
      { q: 'Before showing the means: batches of sizes 32, 32 and 6 have 24, 24 and 0 correct answers. What is pooled accuracy, in percent?', answer: 100 * 48 / 70, tol: 0.005, digits: 2,
        explain: '(24 + 24 + 0)/(32 + 32 + 6) = 48/70 = 24/35. Multiplying by 100 gives 68.57% rounded to two decimals.', reveal(api) { start(api, { mode: 'batches', means: true }); } }
    ]
  });
})();
