/* Lesson 055: Table B as signed rectangles, then correlation and a curved counterexample. */
(function () {
  'use strict';
  const C = Viz.colors, rng = MathX.rng(55);
  const standardize = xs => { const m = MathX.mean(xs), sd = Math.sqrt(MathX.variance(xs)); return xs.map(x => (x - m) / sd); };
  const u = standardize(Array.from({ length: 24 }, () => 2 * rng() - 1));
  const raw = standardize(Array.from({ length: 24 }, () => 2 * rng() - 1));
  const projection = MathX.mean(u.map((x, i) => x * raw[i]));
  const v = standardize(raw.map((x, i) => x - projection * u[i]));
  // Fixed arrays are generated once; no random draw or mutable history is used by draw().
  const table = [[0, 1], [0, 1], [0, 1], [0, 3], [1, 1], [1, 3], [2, 1], [2, 3], [2, 3], [2, 3]];
  function points(s) {
    if (s.mode === 'table') return table;
    if (s.mode === 'parabola') return [[-1, 1], [0, 0], [1, 1]];
    return u.map((x, i) => [x, s.mode === 'constant' ? 1 : s.rho * x + Math.sqrt(Math.max(0, 1 - s.rho * s.rho)) * v[i]]);
  }
  function stats(s) {
    const data = points(s), xs = data.map(d => d[0]), ys = data.map(d => d[1]);
    const mx = MathX.mean(xs), my = MathX.mean(ys), sx = Math.sqrt(MathX.variance(xs)), sy = Math.sqrt(MathX.variance(ys));
    const cov = MathX.mean(data.map(d => (d[0] - mx) * (d[1] - my)));
    return { data, mx, my, sx, sy, cov, rho: sx * sy > 1e-12 ? cov / (sx * sy) : 'undefined: zero standard deviation' };
  }
  function reset(api, values) { api.set(Object.assign({ mode: 'table', rho: 0.6, means: false, rectangles: 0, one: false, normalized: false }, values)); }
  const shown = (s, key) => s.rectangles === 1 && !s.one ? stats(s)[key] : 'reveal the rectangles first';
  Viz.page({
    view: { xmin: -4.2, xmax: 4.2, ymin: -3.2, ymax: 4.6, equal: true },
    state: { mode: 'table', rho: 0.6, means: false, rectangles: 0, one: false, normalized: false },
    draw(p, s) {
      const d = stats(s), grouped = [];
      d.data.forEach(q => { const old = grouped.find(a => a.x === q[0] && a.y === q[1]); if (old) old.count++; else grouped.push({ x: q[0], y: q[1], count: 1 }); });
      p.clear().axes({ step: 1, xlabel: 'x', ylabel: 'y' });
      const selected = s.one ? grouped.slice(0, 1) : grouped;
      if (s.rectangles > 0) selected.forEach(q => {
        const dx = q.x - d.mx, dy = q.y - d.my, col = dx * dy >= 0 ? C.teal : C.orange;
        if (Math.abs(dx * dy) > 1e-12) p.rect(d.mx, d.my, dx * s.rectangles, dy * s.rectangles, { color: col, fill: col, fillAlpha: s.mode === 'cloud' ? 0.035 : 0.16, width: s.mode === 'cloud' ? 0.65 : 1.5 });
      });
      if (s.mode === 'parabola') p.fn(x => x * x, { from: -1.15, to: 1.15, color: C.blue, width: 1.5 });
      if (s.means) {
        p.line(-3.6, d.my, 3.6, d.my, { color: C.dim, dash: [5, 5], width: 1 });
        p.line(d.mx, -2.8, d.mx, 3.8, { color: C.dim, dash: [5, 5], width: 1 });
        p.dot(d.mx, d.my, { color: C.yellow, r: 4 });
        p.text('means', d.mx, d.my, { color: C.yellow, dx: 9, dy: 15, size: 12 });
      }
      grouped.forEach(q => p.dot(q.x, q.y, { color: C.blue, r: s.mode === 'table' ? Math.sqrt(q.count) * 5 : 4 }));
      p.text(s.mode === 'table' ? 'Table B · dot area shows probability' : s.mode === 'parabola' ? 'Y = X² · equal weights on the dots' : s.mode === 'constant' ? 'Constant y · equal weights' : 'Fixed cloud · equal weights', -3.6, 4.2, { color: C.blue, size: 12 });
      if (s.rectangles > 0) {
        p.text('positive area', -3.6, -2.85, { color: C.teal, size: 12 });
        p.text('negative area', 0.5, -2.85, { color: C.orange, size: 12 });
      }
      if (s.one) p.text('(0, 1): p = 3/10', 0, 1, { color: C.blue, dx: -12, dy: 16, align: 'right', size: 12 });
    },
    readouts: [
      { label: 'means (x̄, ȳ)', value: s => s.means ? '(' + Viz.fmt(stats(s).mx, 4) + ', ' + Viz.fmt(stats(s).my, 4) + ')' : 'add the mean cross first' },
      { label: 'σX, σY (divide variances by count)', value: s => s.normalized ? Viz.fmt(stats(s).sx, 4) + ', ' + Viz.fmt(stats(s).sy, 4) : 'reveal normalization first' },
      { label: 'Cov(X,Y) = average signed area', value: s => shown(s, 'cov'), digits: 4 },
      { label: 'ρ = Cov(X,Y)/(σX σY)', value: s => s.normalized ? stats(s).rho : 'reveal normalization first', digits: 4 }
    ],
    steps: [
      { title: 'Do the deviations agree?', see: 'The blue dots are the cells of the lesson’s Table B; dot area represents probability. How can their positions tell us whether X and Y vary together? This is a probability table, so each rectangle will receive its cell’s probability as a weight.',
        say: 'Covariance asks whether deviations from the means tend to have the same sign.', enter(api) { reset(api, {}); } },
      { title: 'Put the cross at the means', see: 'The grey dashed lines cross at the yellow mean point (1, 2). Positions right of the vertical mean line have positive x deviations; positions above the horizontal line have positive y deviations. The blue points stay fixed.',
        say: 'I measure both deviations from their own means.', enter(api) { reset(api, { means: true }); } },
      { title: 'One rectangle gives one product', see: 'A teal rectangle grows from the mean point to the blue point (0, 1). Its signed area is (0 − 1)(1 − 2) = 1 because both deviations are negative. Table B gives this point probability 3/10, so its covariance contribution is 3/10.',
        say: 'Two negative deviations multiply to a positive area, then I weight it by probability.', enter(api) { reset(api, { means: true, one: true }); api.animate({ rectangles: 1 }, 1200, 'inOut'); } },
      { title: 'Average the signed areas', see: 'All rectangles grow from the same mean point: teal for positive products, orange for negative products. Points on a mean line have zero area, so their rectangles are absent. For Table B the weighted sum is 3/10 − 1/10 − 1/10 + 3/10 = 2/5, or Cov(X,Y) = 0.4.',
        say: 'Covariance is the probability weighted average of signed areas.', enter(api) { reset(api, { means: true }); api.animate({ rectangles: 1 }, 1600, 'inOut'); } },
      { title: 'Remove the units', see: 'The rectangles stay fixed while the readouts divide their average by σX σY. For Table B this gives ρ = (2/5)/(√(4/5) × 1) = 1/√5, which rounds to 0.4472. With nonzero standard deviations, correlation lies between −1 and 1.',
        say: 'Correlation is covariance divided by the product of the standard deviations.', enter(api) { reset(api, { means: true, rectangles: 1, normalized: true }); } },
      { title: 'Move the cloud, keep its seed', see: 'The blue cloud changes from correlation 0.6 to −0.6; its means and standard deviations stay fixed. Each point now has equal weight, so covariance is the ordinary average of the signed areas. The cloud is constructed from fixed, centred, orthogonal lists so its displayed correlation matches the slider, up to rounding.',
        say: 'A falling cloud has negative covariance because opposite signed deviations outweigh matching ones.', enter(api) { reset(api, { mode: 'cloud', means: true, rectangles: 1, normalized: true }); api.animate({ rho: -0.6 }, 2400, 'inOut'); } },
      { title: 'Zero correlation can hide a curve', see: 'The blue curve is Y = X²; only its dots at X = −1, 0, 1 carry probability, each with weight 1/3. The orange and teal signed areas cancel, so Cov(X,Y) = ρ = 0, although Y is determined by X. Correlation measures linear association; it does not establish independence.',
        say: 'Zero correlation does not imply independence.', enter(api) { reset(api, { mode: 'parabola', means: true, rectangles: 1, normalized: true }); } }
    ],
    controls: [
      { key: 'rho', label: 'cloud correlation ρ (selects the fixed cloud)', min: -1, max: 1, step: 0.05, digits: 2, change(api) { api.set({ mode: 'cloud', means: true, rectangles: 1, one: false, normalized: true }); } },
      { key: 'mode', label: 'data', type: 'choice', options: [['table', 'Table B: probability weights'], ['cloud', 'Fixed cloud: equal weights'], ['parabola', 'Y = X²: the lesson’s three points'], ['constant', 'Constant y: undefined correlation']], change(api) { api.set({ means: true, rectangles: 1, one: false, normalized: true }); } }
    ],
    predict: [
      { q: 'At (0, 3), with means (1, 2), what is the signed area before probability weighting?', answer: -1, tol: 0.005, digits: 0,
        explain: '(0 − 1)(3 − 2) = (−1) × 1 = −1. Its probability is 1/10, giving contribution −1/10.', reveal(api) { api.goto(3); } },
      { q: 'For equally likely X = −1, 0, 1 and Y = X², what is Cov(X,Y)?', answer: 0, tol: 0.005, digits: 0,
        explain: 'The means are 0 and 2/3. Average the signed areas: (−1/3 + 0 + 1/3)/3 = 0.', reveal(api) { api.goto(6); } }
    ]
  });
})();
