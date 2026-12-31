/* Lesson 051: count equally weighted dice pairs, then distinguish those weights from one seeded record. */
(function () {
  'use strict';
  const C = Viz.colors, omega = Array.from({ length: 36 }, (_, i) => [1 + Math.floor(i / 6), 1 + i % 6]);
  const A = w => w.includes(6), B = w => w[0] + w[1] >= 10, subset = w => w[0] + w[1] >= 11;
  const count = f => omega.filter(f).length, random = MathX.rng(51);
  const record = Array.from({ length: 1000 }, () => Math.floor(random() * omega.length));
  const hits = [0]; record.forEach(i => hits.push(hits[hits.length - 1] + Number(A(omega[i]))));
  const N = s => MathX.clamp(Math.round(s.n), 0, record.length);
  const aCount = s => count(s.mode === 'subset' ? subset : A);
  function enter(api, mode, n = 0) { api.set({ mode, n, correction: 0 }); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { mode: 'space', n: 0, correction: 0 },
    draw(p, s) {
      const b = p.bounds(), X = u => b.xmin + u * (b.xmax - b.xmin), Y = v => b.ymin + v * (b.ymax - b.ymin);
      const text = (v, x, y, o) => p.text(v, X(x), Y(y), o), trial = s.mode === 'trials', n = N(s);
      const left = 0.12, bottom = trial ? 0.48 : 0.15, w = 0.76 / 6, h = (trial ? 0.40 : 0.68) / 6;
      const pos = i => [left + (i % 6 + 0.5) * w, bottom + (5.5 - Math.floor(i / 6)) * h];
      p.clear();
      text('first die: 1 at top → 6 at bottom', 0.12, 0.95, { color: C.dim, size: 12 });
      text('second die: 1 at left → 6 at right', 0.12, trial ? 0.445 : 0.07, { color: C.dim, size: 12 });
      omega.forEach((outcome, i) => {
        const [x, y] = pos(i), a = (s.mode === 'subset' ? subset : A)(outcome), bb = B(outcome);
        let col = C.blue, alpha = 0.04;
        if (s.mode === 'a' || trial) { if (a) { col = C.teal; alpha = 0.28; } }
        if (s.mode === 'overlap' || s.mode === 'union' || s.mode === 'subset') {
          if (a || bb) { col = a && bb ? C.yellow : a ? C.teal : C.orange; alpha = 0.32; }
        }
        if (s.mode === 'complement') { col = bb ? C.orange : C.yellow; alpha = 0.25; }
        p.rect(X(x - w / 2), Y(y - h / 2), X(w) - X(0), Y(h) - Y(0), { color: C.dim, fill: col, fillAlpha: alpha, width: 1 });
        if ((s.mode === 'overlap' || s.mode === 'union') && a && bb) {
          p.dot(X(x - w * 0.17), Y(y), { color: C.teal, r: 3 });
          const t = s.mode === 'union' ? MathX.clamp(s.correction, 0, 1) : 0;
          p.dot(X(x + w * 0.17), Y(y + h * t * 0.4), { color: C.orange, r: 3, alpha: 1 - t });
        }
      });
      if (trial) {
        // Every interpolated trial count is rounded and clamped before indexing the fixed record.
        for (let j = 0; j < n; j++) {
          const i = record[j], [x, y] = pos(i), u = ((j * 37) % 101) / 101 - 0.5, v = ((j * 61) % 103) / 103 - 0.5;
          const drop = j === n - 1 ? Math.abs(s.n - n) * h * 0.4 : 0;
          p.dot(X(x + u * w * 0.7), Y(y + v * h * 0.6 + drop), { color: A(omega[i]) ? C.teal : C.dim, r: 1.6 });
        }
        const gx = k => 0.12 + 0.76 * Math.log10(k) / 3, gy = f => 0.12 + 0.23 * f;
        p.line(X(0.12), Y(0.12), X(0.88), Y(0.12), { color: C.dim, width: 1 });
        p.line(X(0.12), Y(0.12), X(0.12), Y(0.35), { color: C.dim, width: 1 });
        p.line(X(0.12), Y(gy(count(A) / 36)), X(0.88), Y(gy(count(A) / 36)), { color: C.yellow, dash: [4, 4], width: 1 });
        p.path(Array.from({ length: n }, (_, j) => [X(gx(j + 1)), Y(gy(hits[j + 1] / (j + 1)))]), { color: C.teal, width: 1.3 });
        if (n) p.dot(X(gx(n)), Y(gy(hits[n] / n)), { color: C.teal, r: 3 });
        text('0', 0.10, 0.12, { align: 'right', size: 11 }); text('1', 0.10, 0.35, { align: 'right', size: 11 });
        text('N: 1', 0.12, 0.06, { size: 11 }); text('1000 (log scale)', 0.88, 0.06, { align: 'right', size: 11 });
        text('frequency of A; yellow: P(A) = 11/36', 0.12, 0.395, { size: 12 });
      } else {
        const caption = { space: 'Ω: 36 outcomes, weight 1/36 each', a: 'teal A: at least one six', overlap: 'yellow overlap: counted twice',
          union: '11 + 6 − 5 = 12 outcomes in A ∪ B', complement: 'yellow Bᶜ: sum below 10', subset: 'A: sum ≥ 11, contained in orange B: sum ≥ 10' };
        text(caption[s.mode], 0.12, 0.89, { color: C.text, size: 12 });
      }
    },
    readouts: [
      { label: 'P(A) = |A| / |Ω|', value: s => aCount(s) + '/36 = ' + Viz.fmt(aCount(s) / 36, 6) },
      { label: 'P(B)', value: () => '6/36 = ' + Viz.fmt(count(B) / 36, 6) },
      { label: 'P(A ∩ B)', value: s => count(w => (s.mode === 'subset' ? subset : A)(w) && B(w)) + '/36' },
      { label: 'P(A ∪ B)', value: s => count(w => (s.mode === 'subset' ? subset : A)(w) || B(w)) + '/36' },
      { label: 'P(Bᶜ)', value: () => count(w => !B(w)) + '/36' },
      { label: 'B without A: count / 36', value: s => count(w => B(w) && !(s.mode === 'subset' ? subset : A)(w)) + '/36' },
      { label: 'P(B) − P(A): difference only when A ⊆ B here', value: s => String(count(B) - aCount(s)).replace('-', '−') + '/36' },
      { label: 'trial record: hits / N; frequency', value: s => N(s) ? hits[N(s)] + '/' + N(s) + '; ' + Viz.fmt(hits[N(s)] / N(s), 6) : 'N = 0; frequency undefined' }
    ],
    steps: [
      { title: 'Which cells belong to an event?', see: 'How can a set of outcomes have a probability? The blue grid is Ω for two independent fair dice: each cell is one ordered pair, with the first die choosing the row and the second choosing the column. All 36 cells have weight 1/36; cell area represents weight only because this model is uniform.', say: 'an event is a set of outcomes, and its probability is their total weight.', enter(api) { enter(api, 'space'); } },
      { title: 'Count one event', see: 'Teal A means at least one six. Its last row and last column contain 6 + 6 − 1 = 11 cells: their corner is the same outcome. Thus P(A) = 11/36.', say: 'eleven of the thirty-six equally likely pairs contain a six.', enter(api) { enter(api, 'a'); } },
      { title: 'Adding two probabilities counts the overlap twice', see: 'Orange B means sum at least 10 and contains 6 cells. The 5 yellow cells belong to both A and B; each carries a teal count and an orange count. Adding P(A) + P(B) counts 17 contributions although the union contains only 12 outcomes. Subtracting all of P(A) from P(B) gives −5/36, although P(B without A) is 1/36.', say: 'the overlap appears in both counts, so adding them counts it twice.', enter(api) { enter(api, 'overlap'); } },
      { title: 'Remove the extra count', see: 'One orange count lifts away from each yellow overlap cell; the teal count remains. Subtracting the 5 duplicated contributions gives P(A ∪ B) = (11 + 6 − 5)/36 = 12/36 = 1/3. Removing the extra count does not remove the outcome from the union.', say: 'P of A union B equals P of A plus P of B minus P of A intersect B.', enter(api) { enter(api, 'union'); api.animate({ correction: 1 }, 1600, 'inOut'); } },
      { title: 'The complement fills the rest', see: 'Keep orange B fixed and highlight its complement in yellow. The 30 yellow cells have sum below 10, so P(Bᶜ) = 30/36 = 5/6. Together the complement and B use every cell exactly once.', say: 'P of B complement equals one minus P of B.', enter(api) { enter(api, 'complement'); } },
      { title: 'Containment permits subtraction', see: 'Here A changes meaning to the lesson’s containment example: sum at least 11. Its 3 yellow overlap cells all lie inside the 6 cells of B; the other 3 stay orange. Hence P(A) ≤ P(B) and P(B without A) = (6 − 3)/36 = 1/12.', say: 'when A is contained in B, subtracting P of A leaves P of B without A.', enter(api) { enter(api, 'subset'); } },
      { title: 'A record starts to fill the cells', see: 'Restore A to at least one six, shown in teal, and drop trials from a fixed seeded record into the grid. The teal curve below is the frequency of A; the yellow line is the fixed probability 11/36. The horizontal axis is logarithmic, so equal distances multiply the trial count.', say: 'a probability belongs to the model; an observed frequency belongs to a record.', enter(api) { enter(api, 'trials'); api.animate({ n: 30 }, 3000, 'inOut'); } },
      { title: 'More trials, the same model', see: 'Continue the same record and use the slider to inspect its prefixes. The teal frequency wanders near the yellow model line as more trials arrive; its error need not decrease at every trial. The record shows hits divided by N, while the model still gives P(A) = 11/36; a finite record does not prove convergence.', say: 'the observed frequency changes with the record, while the model probability stays fixed.', enter(api) { enter(api, 'trials', 30); api.animate({ n: 1000 }, 4000, 'inOut'); } }
    ],
    controls: [{ key: 'n', label: 'trials N (switches to the record)', min: 0, max: 1000, step: 1, change(api) { api.set({ mode: 'trials', correction: 0 }); } }],
    predict: [
      { q: 'With 11 cells in A, 6 in B and 5 in both, what is P(A ∪ B) as a decimal?', answer: count(w => A(w) || B(w)) / 36, tol: 0.0005, digits: 6,
        explain: '(11 + 6 − 5)/36 = 12/36 = 1/3. Count the overlap once, not twice.', reveal(api) { api.goto(3); } },
      { q: 'B contains 6 of the 36 outcomes. What is P(Bᶜ) as a decimal?', answer: count(w => !B(w)) / 36, tol: 0.0005, digits: 6,
        explain: '(36 − 6)/36 = 30/36 = 5/6. B and its complement partition the space.', reveal(api) { api.goto(4); } }
    ]
  });
})();
