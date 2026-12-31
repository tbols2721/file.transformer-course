/* Lesson 020: chosen operations, eventual bounds, and graph representation counts. */
(function () {
  'use strict';
  const C = Viz.colors, base = { mode: 'dots', loop: 'single', n: 4, reveal: 1, log: true, upper: 12, n0: 1, fail: false };
  const integer = (x, lo, hi) => MathX.clamp(Math.round(x), lo, hi), T = n => 3 * n * n + 2 * n + 7;
  const counts = { single: n => n, ordered: n => n * n, unordered: n => n * (n - 1) / 2 };
  const colors = { single: C.teal, ordered: C.blue, unordered: C.orange };
  const threshold = s => integer(s.n0, 1, 24), witness = s => s.upper >= T(threshold(s)) / threshold(s) ** 2;
  const counterexample = s => Math.max(threshold(s), Math.floor(s.upper) + 1);
  function enter(api, values, target) { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 2400, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, equal: true }, state: base,
    draw(p, s) {
      p.clear();
      const bounds = p.bounds(), X = t => MathX.lerp(bounds.xmin, bounds.xmax, t), Y = t => MathX.lerp(bounds.ymin, bounds.ymax, t);
      const dot = (x, y, o) => p.dot(X(x), Y(y), o), text = (str, x, y, o) => p.text(str, X(x), Y(y), o);
      const line = (x, y, u, v, o) => p.line(X(x), Y(y), X(u), Y(v), o), n = integer(s.n, 0, 24);
      if (s.mode === 'dots' || s.mode === 'growth') {
        const wide = s.mode === 'dots', left = 0.08, right = wide ? 0.92 : 0.40, visits = [];
        if (s.loop === 'single') for (let i = 0; i < n; i++) visits.push([i, 0]);
        else for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (s.loop === 'ordered' || i < j) visits.push([i, j]);
        const visible = integer(s.reveal * visits.length, 0, visits.length), denom = Math.max(1, n - 1);
        const size = Math.min(X(right) - X(left), Y(0.83) - Y(0.17)), cx = X((left + right) / 2), cy = Y(0.5);
        visits.slice(0, visible).forEach(([i, j]) => p.dot(s.loop === 'single' ? X(MathX.lerp(left, right, n === 1 ? 0.5 : i / denom)) : cx + size * (n === 1 ? 0 : i / denom - 0.5), s.loop === 'single' ? cy : cy + size * (n === 1 ? 0 : j / denom - 0.5), { color: colors[s.loop], r: n > 8 ? 2 : 5 }));
        text(s.loop === 'single' ? 'one dot per visit' : s.loop === 'ordered' ? 'one dot per ordered pair' : 'one dot per pair i < j', (left + right) / 2, 0.93, { color: colors[s.loop], align: 'center', size: 13 });
        if (!n || !visits.length) text('no visits', (left + right) / 2, 0.5, { color: C.dim, align: 'center' });
        if (wide) return;
      }
      if (s.mode === 'growth' || s.mode === 'bound') {
        const bound = s.mode === 'bound', left = bound ? 0.10 : 0.51, right = 0.92, bottom = 0.15, top = 0.84;
        const limit = bound && s.fail ? Math.max(24, Math.ceil(s.upper) + 4, threshold(s) + 4) : 24;
        const series = bound ? [[s.fail ? 'n²' : 'T(n)', s.fail ? counts.ordered : T, C.blue], ['C g(n)', x => s.upper * (s.fail ? x : x * x), C.orange]] :
          [['n', counts.single, C.teal], ['n²', counts.ordered, C.blue], ['n(n−1)/2', counts.unordered, C.orange], ['log₂ n', Math.log2, C.dim], ['2ⁿ', x => 2 ** x, C.purple]];
        if (bound && !s.fail) series.push(['3n²', x => 3 * x * x, C.teal]);
        const max = Math.max(...series.map(row => row[1](limit))), log = s.log, maxY = log ? Math.log10(max) : max;
        const gx = x => MathX.lerp(left, right, (x - 1) / (limit - 1));
        const gy = y => MathX.lerp(bottom, top, (log ? Math.log10(y) : y) / maxY);
        line(left, bottom, right, bottom, { color: C.dim, width: 1 }); line(left, bottom, left, top, { color: C.dim, width: 1 });
        text('n: 1 … ' + limit, right, 0.08, { color: C.dim, align: 'right', size: 12 });
        text(log ? 'log vertical; zero omitted' : 'linear vertical', left, 0.92, { color: C.dim, size: 12 });
        [0.25, 0.5, 0.75, 1].forEach(t => line(left, MathX.lerp(bottom, top, t), right, MathX.lerp(bottom, top, t), { color: C.grid, width: 1 }));
        text(Viz.fmt(max, 0), left, top, { color: C.dim, align: 'right', dx: -6, size: 11 });
        series.forEach(([name, f, color], index) => {
          const points = [];
          for (let x = 1; x <= limit; x++) { const y = f(x); points.push((log && y <= 0) ? null : [X(gx(x)), Y(gy(y))]); }
          p.path(points, { color, width: 2 });
          text(name, 0.08 + 0.84 * index / series.length, 0.025, { color, size: 11 });
        });
        if (bound) {
          const n0 = threshold(s);
          line(gx(n0), bottom, gx(n0), top, { color: C.yellow, dash: [4, 5], width: 1.5 });
          for (let j = n0; j <= limit; j++) if ((s.fail ? j * j : T(j)) > s.upper * (s.fail ? j : j * j)) dot(gx(j), gy(s.fail ? j * j : T(j)), { color: C.red, r: 3 });
          text('n₀', gx(n0), bottom, { color: C.yellow, dx: n0 === limit ? -7 : 7, dy: -12, align: n0 === limit ? 'right' : 'left', size: 12 });
        } else if (n >= 1 && (counts[s.loop](n) > 0 || !log)) dot(gx(n), gy(counts[s.loop](n)), { color: C.yellow, r: 6 });
      } else if (s.mode === 'storage') {
        const m = Math.max(0, n - 1), d = Math.max(1, n), names = 'ABCDEFGHIJKLMNOPQRSTUVWX';
        text('matrix: vertex order', 0.07, 0.94, { color: C.blue, size: 12 });
        text('lists: row + neighbours', 0.57, 0.94, { color: C.blue, size: 12 });
        for (let i = 0; i < n; i++) {
          const y = 0.83 - 0.67 * (i + 0.5) / d, neighbors = [i - 1, i + 1].filter(j => j >= 0 && j < n);
          for (let j = 0; j < n; j++) dot(0.07 + 0.37 * (j + 0.5) / d, y, { color: Math.abs(i - j) === 1 ? C.orange : C.dim, ring: Math.abs(i - j) !== 1, r: n > 8 ? 2 : 5 });
          dot(0.60, y, { color: C.blue, r: n > 8 ? 2 : 5 });
          neighbors.forEach((j, index) => dot(0.72 + index * 0.12, y, { color: C.orange, r: n > 8 ? 2 : 5 }));
          if (n <= 4) text(names[i] + ': ' + neighbors.map(j => names[j]).join(', '), 0.60, y, { color: C.dim, dy: 18, size: 12 });
        }
        text((n ? 'path graph; m = ' : 'empty graph; m = ') + m, 0.07, 0.07, { color: C.dim, size: 13 });
        text('entries, not bytes', 0.93, 0.07, { color: C.dim, align: 'right', size: 13 });
      }
    },
    readouts: [
      { label: 'input size n', value: s => integer(s.n, 0, 24), digits: 0 },
      { label: 'single / ordered / unordered visits', value: s => { const n = integer(s.n, 0, 24); return [n, n * n, n * (n - 1) / 2].join(' / '); } },
      { label: 'eventual upper bound for chosen C, n₀', value: s => s.mode !== 'bound' ? '—' : s.fail ? 'fails: n²/n = n is unbounded' : witness(s) ? 'holds for every integer n ≥ n₀ (ratio decreases)' : 'fails at n₀' },
      { label: 'T(n₀) / n₀² (decreases toward 3)', value: s => s.mode === 'bound' && !s.fail ? T(threshold(s)) / threshold(s) ** 2 : '—', digits: 4 },
      { label: 'counterexample n; n² > Cn', value: s => s.mode === 'bound' && s.fail ? counterexample(s) + '; ' + counterexample(s) ** 2 + ' > ' + Viz.fmt(s.upper * counterexample(s), 2) : '—' },
      { label: 'path storage: matrix n² / lists n + 2m', value: s => { const n = integer(s.n, 0, 24); return s.mode === 'storage' ? n * n + ' / ' + (n + 2 * Math.max(0, n - 1)) : '—'; } }
    ],
    steps: [
      { title: 'Which operation are we counting?', see: 'Each teal dot is one visit in a single loop over n = 4 items. The row has 4 dots. What changes when the body visits pairs of items instead?', say: 'name the operation before counting how often it runs.', enter(api) { enter(api, { reveal: 0 }, { reveal: 1 }); } },
      { title: 'All ordered pairs make a square', see: 'Each blue dot now names one ordered pair, including equal indices. There are 4 choices for each index, so 4 × 4 = 16 dots. These are pair visits, not elapsed seconds.', say: 'a loop over every ordered pair performs n squared pair visits.', enter(api) { enter(api, { loop: 'ordered', reveal: 0 }, { reveal: 1 }); } },
      { title: 'Keep only pairs with i less than j', see: 'The orange triangle keeps each distinct unordered pair once. Its column counts are 3, 2, 1, 0, giving 6 visits at n = 4. The formula is n(n−1)/2; including the diagonal would count a different operation.', say: 'four times three divided by two gives six distinct unordered pairs.', enter(api) { enter(api, { loop: 'unordered', reveal: 0 }, { reveal: 1 }); } },
      { title: 'Let the input grow', see: 'As n grows from 4 to 16, the orange triangle grows from 6 to 120 dots and the yellow point follows its count on the right. Teal n, blue n², orange n(n−1)/2, grey log₂ n and purple 2ⁿ are comparison curves joining integer inputs; log₂ n is not the rounded halving count. Switch the vertical scale to see how the exponential compresses the other curves on a linear axis.', say: 'an exact count and its growth class answer different questions.', enter(api) { enter(api, { mode: 'growth', loop: 'unordered' }, { n: 16 }); } },
      { title: 'Choose a fixed upper constant and threshold', see: 'Blue T(n) = 3n² + 2n + 7 lies between teal 3n² and orange 12n² for every integer n ≥ 1. The yellow threshold marks n₀; red dots would mark violations beyond it. The picture checks a finite range; the proof uses n ≤ n² and 1 ≤ n² to give T(n) ≤ 12n² for all n ≥ 1.', say: 'choose a constant and a threshold first, then require the bound for every later input size.', enter(api) { enter(api, { mode: 'bound', log: false }); } },
      { title: 'A tighter upper bound may start later', see: 'Set C = 4 and n₀ = 4: T(4) = 63 is below 4 × 4² = 64. The ratio T(n)/n² = 3 + 2/n + 7/n² decreases for positive n, so this upper bound holds for every integer n ≥ 4. Together with the teal lower bound 3n², it proves T(n) = Θ(n²).', say: 'big O bounds above, big omega bounds below, and theta requires both.', enter(api) { enter(api, { mode: 'bound', upper: 4, n0: 4, log: false }); } },
      { title: 'No fixed linear bound can cover a square', see: 'Blue n² meets orange Cn at n = C, here C = 20; red dots mark later violations. For any positive C and any n₀, choose an integer n at least n₀ and larger than C: then n² > Cn. Moving the sliders changes the counterexample, so n² is not O(n).', say: 'no fixed constant times n bounds n squared for every sufficiently large n.', enter(api) { enter(api, { mode: 'bound', upper: 20, fail: true, log: false }); } },
      { title: 'Count the representation too', see: 'For the path A–B–C–D, the left matrix reserves 16 entries: 6 orange edge entries and 10 grey zeros. The right lists use 4 blue row entries plus 6 orange neighbour entries, hence 10 entries. Each undirected edge appears twice, so lists use n + 2m = Θ(n + m), while the matrix uses n²; these are entries, not bytes or seconds.', say: 'the matrix stores every ordered pair, while the lists store rows and existing neighbours.', enter(api) { enter(api, { mode: 'storage' }); } }
    ],
    controls: [
      { key: 'n', label: 'items or path vertices n', min: 0, max: 24, step: 1 },
      { key: 'loop', label: 'loop to count', type: 'choice', options: [['single', 'single visits'], ['ordered', 'all ordered pairs'], ['unordered', 'distinct unordered pairs']], change(api) { api.set({ mode: 'growth', reveal: 1 }); } },
      { key: 'log', label: 'logarithmic vertical axis', type: 'check' },
      { key: 'upper', label: 'upper constant C (fixed independently of n)', min: 1, max: 40, step: 0.25, change(api) { api.set({ mode: 'bound' }); } },
      { key: 'n0', label: 'threshold n₀', min: 1, max: 24, step: 1, change(api) { api.set({ mode: 'bound' }); } },
      { key: 'fail', label: 'try the impossible bound n² = O(n)', type: 'check', change(api) { api.set({ mode: 'bound' }); } }
    ],
    predict: [
      { q: 'For n = 8, how many pair visits does the loop with i < j make?', answer: 28, tol: 0.005, digits: 0, explain: '8 × (8 − 1)/2 = 8 × 7/2 = 28, also 7 + 6 + 5 + 4 + 3 + 2 + 1 + 0.', reveal(api) { enter(api, { loop: 'unordered', n: 8 }); } },
      { q: 'For T(n) = 3n² + 2n + 7 and C = 4, what is the smallest positive integer n₀ giving T(n) ≤ 4n² for all n ≥ n₀?', answer: 4, tol: 0.005, digits: 0, explain: 'At n = 3, 2n + 7 = 13 > 9 = n²; at n = 4, 15 < 16. The ratio 3 + 2/n + 7/n² decreases for positive n, so all later n work.', reveal(api) { api.goto(5); } }
    ]
  });
})();
