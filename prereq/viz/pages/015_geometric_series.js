/* Lesson 015: signed lengths add to the partial sum S_n. */
(function () {
  'use strict';
  const C = Viz.colors, count = s => Math.max(0, Math.floor(s.n + 1e-9));
  const sum = (a, r, n) => n ? MathX.polyval(new Array(n).fill(a), r) : 0;
  const converges = s => Math.abs(s.r) < 1;
  const tail = s => count(s) === 0 ? s.a / (1 - s.r) : s.a * s.r ** count(s) / (1 - s.r);
  function start(api, a, r, n, showTail, end) {
    api.set({ a, r, n, showTail });
    if (end !== undefined) api.animate({ n: end }, 3000, 'inOut');
  }
  Viz.page({
    view: { xmin: -20, xmax: 180, ymin: -0.55, ymax: 1.65 },
    state: { a: 80, r: 0.5, n: 0, showTail: false },
    draw(p, s) {
      const n = count(s), sums = Array.from({ length: n + 1 }, (_, k) => sum(s.a, s.r, k));
      const limit = converges(s) ? s.a / (1 - s.r) : null;
      const extents = sums.concat([s.a], s.showTail && limit !== null ? [limit] : []);
      const lo = Math.min(0, ...extents), hi = Math.max(...extents), span = Math.max(s.a, hi - lo);
      p.setView({ xmin: lo - 0.12 * span, xmax: hi + 0.15 * span, ymin: -0.55, ymax: 1.65 });
      p.clear();
      p.line(lo, -0.28, hi, -0.28, { color: C.dim, width: 1 });
      p.text('0', 0, -0.28, { color: C.dim, align: 'center', dy: 20 });
      p.text('Sₙ = ' + Viz.fmt(sums[n], 3).replace('-', '−'), lo, 1.48, { color: C.yellow, size: 14 });
      for (let k = 0; k < n; k++) {
        const left = sums[k], right = sums[k + 1], y = s.r < 0 ? 1.12 - 0.1 * k : 0.65;
        if (right !== left) {
          p.rect(Math.min(left, right), y, Math.abs(right - left), 0.065, { color: C.blue, fill: C.blue, fillAlpha: 0.5, width: 1 });
          if (s.r < 0) p.arrow(left, y + 0.0325, right, y + 0.0325, { color: C.blue, width: 1.5, head: 6 });
        }
        if (s.r < 0 && k) p.line(left, y + 0.065, left, y + 0.1, { color: C.dim, width: 1 });
        if (s.r === 0.5 && n <= 4) p.text(Viz.fmt(right - left, 0), (left + right) / 2, y, { color: C.blue, align: 'center', dy: -20, size: 12 });
      }
      const endY = s.r < 0 ? 1.1525 - 0.1 * Math.max(0, n - 1) : 0.6825;
      p.dot(sums[n], n ? endY : 0.6825, { color: C.yellow, r: 5 });
      if (s.showTail && limit !== null) {
        p.line(limit, 0.2, limit, 1.22, { color: C.teal, dash: [5, 4], width: 1.5 });
        p.text('limit ' + Viz.fmt(limit, 3), limit, 1.24, { color: C.teal, align: 'center', dy: -12, size: 13 });
        const tailY = s.r < 0 ? -0.15 : 0.22;
        if (tail(s) !== 0) p.arrow(sums[n], tailY, limit, tailY, { color: C.orange, width: 2 });
      }
    },
    readouts: [
      { label: 'first term a', value: s => Number(s.a), digits: 0 },
      { label: 'ratio r', value: s => s.r, digits: 2 },
      { label: 'number of terms n', value: count, digits: 0 },
      { label: 'Sₙ = a(1 − rⁿ)/(1 − r); at r = 1: an', value: s => sum(s.a, s.r, count(s)), digits: 6 },
      { label: 'limit a/(1 − r), only for |r| < 1', value: s => converges(s) && s.showTail ? Viz.fmt(s.a / (1 - s.r), 6) : converges(s) ? 'show the tail to reveal' : 'no finite limit' },
      { label: 'signed tail a rⁿ/(1 − r)', value: s => converges(s) && s.showTail ? Viz.fmt(tail(s), 6) : converges(s) ? 'show the tail to reveal' : 'no convergent tail' }
    ],
    steps: [
      { title: 'Can smaller additions have a finite total?', see: 'The yellow dot marks the empty sum at zero on the grey number line. Start with a = 80 and multiply each new term by r = 1/2; no terms have been added yet. Where will the running total settle?',
        say: 'the sum starts at zero, before any terms are added.', enter(api) { start(api, 80, 0.5, 0, false); } },
      { title: 'Add the first length', see: 'The blue bar adds the first term, 80, from left to right. The yellow dot moves to its right end, so S₁ = 80. The ratio stays at 1/2.',
        say: 'the first partial sum is eighty.', enter(api) { start(api, 80, 0.5, 0, false, 1); } },
      { title: 'Add three more lengths', see: 'The next blue bars have lengths 40, 20 and 10. They meet end to end, and the yellow dot finishes at S₄ = 150. A term is one bar; a partial sum is the horizontal position after adding the bars.',
        say: 'eighty plus forty plus twenty plus ten equals one hundred and fifty.', enter(api) { start(api, 80, 0.5, 1, false, 4); } },
      { title: 'Show what is still missing', see: 'The teal dashed line marks the limit 160. The orange arrow from S₄ = 150 to the limit has length 10. With a = 80 and r = 1/2, each new term fills half the gap that remains.',
        say: 'the limit is one hundred and sixty, and after four terms the tail is ten.', enter(api) { start(api, 80, 0.5, 4, true); } },
      { title: 'A negative ratio reverses each addition', see: 'Now use the lesson’s other example, a = 1 and r = −1/2. Blue signed bars occupy separate lanes so that their overlaps stay visible; lane height has no numerical meaning. The yellow endpoint jumps across the teal limit 2/3 while the orange signed tail shrinks.',
        say: 'with a negative half as the ratio, partial sums alternate around two thirds.', enter(api) { start(api, 1, -0.5, 0, true, 6); } },
      { title: 'At a ratio of one, count equal bars', see: 'With a = 80 and r = 1, every blue bar has length 80. The yellow endpoint advances by the same amount each time, so Sₙ = 80n. There is no finite limit and no tail arrow.',
        say: 'when the ratio is one, the partial sum is the first term times the number of terms.', enter(api) { start(api, 80, 1, 0, false, 6); } },
      { title: 'A ratio larger than one grows the additions', see: 'With a = 80 and r = 1.5, the blue bars grow instead of shrinking. The horizontal scale refits to keep the yellow endpoint visible; read Sₙ below to track its growth. For this nonzero first term, |r| ≥ 1 prevents convergence; try r = −1 to see jumps that never shrink.',
        say: 'a nonzero geometric series cannot converge if the terms do not tend to zero.', enter(api) { start(api, 80, 1.5, 0, false, 6); } },
      { title: 'Finite sums approach the limit', see: 'Return to a = 80 and r = 1/2, and add more blue bars. For |r| < 1, Sₙ = a(1 − rⁿ)/(1 − r) approaches a/(1 − r), because the signed tail a rⁿ/(1 − r) tends to zero. The orange tail may become too short to see, so use its read-out to distinguish a small gap from zero.',
        say: 'for a ratio with absolute value less than one, the partial sums approach a divided by one minus r.', enter(api) { start(api, 80, 0.5, 4, true, 12); } }
    ],
    controls: [
      { key: 'r', label: 'ratio r', min: -1.5, max: 1.5, step: 0.05, digits: 2 },
      { key: 'n', label: 'number of terms n', min: 0, max: 12, step: 1 },
      { key: 'a', label: 'first term a', type: 'choice', options: [[80, '80: halving example'], [1, '1: alternating example']], change(api) { api.set({ a: Number(api.state.a) }); } },
      { key: 'showTail', label: 'show limit and signed tail when |r| < 1', type: 'check' }
    ],
    predict: [
      { q: 'For a = 80 and r = 1/2, what is S₅ after adding the fifth term?', answer: 155, tol: 0.005, digits: 0,
        explain: 'The fifth term is 80 × (1/2)⁴ = 5. Add it to S₄ = 150 to get 155.', reveal(api) { start(api, 80, 0.5, 4, false, 5); } },
      { q: 'For a = 80 and r = 1/2, what is the tail after n = 8 terms?', answer: 0.625, tol: 0.0005, digits: 3,
        explain: 'The tail is 160 × (1/2)⁸ = 160/256 = 0.625.', reveal(api) { start(api, 80, 0.5, 8, true); } }
    ]
  });
})();
