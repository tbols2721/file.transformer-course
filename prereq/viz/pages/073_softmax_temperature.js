/* Lesson 073: shift and temperature act differently on the lesson's scores. */
(function () {
  'use strict';
  const C = Viz.colors, base = { T: 1, c: 0, example: 'worked', stage: 1 };
  const scores = s => s.example === 'exact' ? [Math.log(2), 0, 0] : [2, 1, 0];
  function calculate(z) {
    const m = Math.max(...z), weights = z.map(v => Math.exp(v - m)), total = weights.reduce((a, b) => a + b, 0);
    return { m, p: weights.map(v => v / total), lse: m + Math.log(total), gap: Math.log(total), upper: m + Math.log(z.length) };
  }
  const current = s => calculate(scores(s).map(v => v / s.T + s.c));
  const vector = (a, n) => '(' + a.map(v => Viz.fmt(v, n)).join(', ') + ')';
  const explore = api => api.set({ stage: 7 });
  Viz.page({
    view: { xmin: -0.4, xmax: 6.4, ymin: -0.28, ymax: 1.75 },
    state: { ...base },
    draw(p, s) {
      const d = current(s), reference = calculate(scores(s)), positions = [1, 3, 5];
      p.clear();
      [0, 0.5, 1].forEach(y => {
        p.line(0.2, y, 5.8, y, { color: C.grid, width: 1 });
        p.text(String(y), 0.2, y, { color: C.dim, align: 'right', dx: -8, size: 12 });
      });
      positions.forEach((x, i) => {
        p.rect(x - 0.45, 0, 0.4, reference.p[i], { color: C.teal, fill: C.teal, fillAlpha: 0.35, width: 2 });
        if (s.stage >= 2) p.rect(x + 0.05, 0, 0.4, d.p[i], { color: C.orange, fill: C.orange, fillAlpha: 0.65, width: 2 });
        p.text('class ' + (i + 1), x, 0, { dy: 22, align: 'center', color: C.dim, size: 12 });
      });
      if (s.stage >= 4) p.line(0.2, 1 / 3, 5.8, 1 / 3, { color: C.dim, dash: [4, 4], width: 1 });
      p.text('u = z/T + c = ' + vector(scores(s).map(v => v / s.T + s.c), 2), 3, 1.75, { color: C.text, align: 'center', size: 13 });
      if (s.stage >= 7) {
        const left = 0.6, right = 5.4, y = 1.27, x = left + (right - left) * d.gap / Math.log(3);
        p.line(left, y, right, y, { color: C.dim, width: 2 });
        [left, right].forEach(t => p.line(t, y - 0.035, t, y + 0.035, { color: C.dim, width: 2 }));
        p.dot(x, y, { color: C.yellow, r: 6 });
        p.text('m', left, y, { dy: 20, align: 'center', color: C.dim, size: 12 });
        p.text('m + ln 3', right, y, { dy: 20, align: 'center', color: C.dim, size: 12 });
        p.text('A(u)', x, y, { dy: -18, align: 'center', color: C.yellow, size: 12 });
      }
    },
    readouts: [
      { label: 'p₁(u)', value: s => current(s).p[0], digits: 6 },
      { label: 'p₂(u)', value: s => current(s).p[1], digits: 6 },
      { label: 'p₃(u)', value: s => current(s).p[2], digits: 6 },
      { label: 'm = max(u)', value: s => current(s).m, digits: 6 },
      { label: 'A(u) = LSE(u)', value: s => current(s).lse, digits: 6 },
      { label: 'max(u) + ln 3', value: s => current(s).upper, digits: 6 },
      { label: 'stable scores u − m', value: s => vector(scores(s).map(v => (v - Math.max(...scores(s))) / s.T), 3) },
      { label: 'direct Σ exp(u), floating point', value: s => {
        const total = scores(s).reduce((a, v) => a + Math.exp(v / s.T + s.c), 0);
        return !Number.isFinite(total) ? 'overflow' : total === 0 ? 'all weights underflow to zero' : total.toExponential(3);
      } }
    ],
    steps: [
      { title: 'What changes the probabilities?', see: 'The teal bars are softmax of the lesson scores z = (2, 1, 0). Their heights are probabilities on the scale from 0 to 1. Will adding the same number to every score do the same thing as dividing every score by a temperature?',
        say: 'Softmax exponentiates the scores and divides by the sum.', enter(api) { api.set({ ...base }); } },
      { title: 'Move every score together', see: 'The orange bars use u = z/T + c, with T held at 1 while c moves from 0 to 100. The teal bars keep the original scores; each orange bar stays at its teal neighbour’s height. At the endpoint the scores are (102, 101, 100), but the probabilities have not changed.',
        say: 'Adding one common constant leaves all score differences unchanged.', enter(api) { api.set({ ...base, stage: 2 }); api.animate({ c: 100 }, 2400, 'inOut'); } },
      { title: 'Use that freedom to center the scores', see: 'The orange scores move from (102, 101, 100) to (0, −1, −2); the teal probabilities remain the reference. At T = 1 the final shift c = −2 subtracts the original maximum. The stable calculation subtracts the current maximum before every exponential, so its largest exponential is 1.',
        say: 'Subtracting the maximum preserves the probabilities and keeps every exponential at most one.', enter(api) { api.set({ ...base, stage: 3, c: 100 }); api.animate({ c: -2 }, 2400, 'inOut'); } },
      { title: 'Lower temperature stretches the gaps', see: 'With c fixed at 0, T falls from 1 to 0.25 and the orange first bar rises to 0.981690. Teal still marks the original distribution, and the grey dashed line marks the uniform probability 1/3. As positive T tends to zero, this unique largest score takes all the mass in the limit.',
        say: 'A lower positive temperature stretches score differences.', enter(api) { api.set({ ...base, stage: 4 }); api.animate({ T: 0.25 }, 2500, 'inOut'); } },
      { title: 'Raise temperature to level the bars', see: 'T now rises from 0.25 to 10 while c stays at 0. The orange probabilities approach the grey uniform line; at the endpoint they are 0.367165, 0.332225 and 0.300610. They approach 1/3 as T grows without bound, but they are not equal at this finite temperature.',
        say: 'A higher temperature shrinks score differences toward zero.', enter(api) { api.set({ ...base, stage: 5, T: 0.25 }); api.animate({ T: 10 }, 2800, 'inOut'); } },
      { title: 'A large shift exposes the numerical failure', see: 'Return to T = 1 and raise c from 0 to 1000; orange again matches teal. Direct exponentials overflow at the endpoint, as the read-out reports, while the centered scores remain (0, −1, −2). At c = −1000 all direct weights underflow to zero; centering still gives finite probabilities for these score gaps.',
        say: 'A stable formula avoids overflowing exponentials without changing the mathematical distribution.', enter(api) { api.set({ ...base, stage: 6 }); api.animate({ c: 1000 }, 2200, 'inOut'); } },
      { title: 'Log-sum-exp is a smooth maximum', see: 'At the original scores, the yellow point marks A(z) = LSE(z) = 2.407606 on the separate ruler above the bars. Its endpoints are max(z) = 2 and max(z) + ln 3 = 3.098612. For any finite scores, max(u) ≤ A(u) ≤ max(u) + ln 3; the ruler follows that interval as the controls change. The probability axis below and this score ruler use different units.',
        say: 'Log sum exp lies between the maximum score and that maximum plus the natural log of the class count.', enter(api) { api.set({ ...base, stage: 7 }); } }
    ],
    controls: [
      { key: 'T', label: 'positive temperature T', min: 0.1, max: 20, step: 0.05, digits: 2, change: explore },
      { key: 'c', label: 'common shift c after division by T', min: -1000, max: 1000, step: 1, change: explore },
      { key: 'example', label: 'lesson scores z', type: 'choice', options: [['worked', '(2, 1, 0)'], ['exact', '(ln 2, 0, 0)']], change: explore }
    ],
    predict: [
      { q: 'Use the lesson’s exact example z = (ln 2, 0, 0). At T = 1, after adding c = 100 to every score, what is the first probability?', answer: 0.5, tol: 0.000001, digits: 6,
        explain: 'The common factor exp(100) cancels. The weights are proportional to (2, 1, 1), so the first share is 2/(2 + 1 + 1) = 1/2.', reveal(api) { api.set({ ...base, stage: 7, example: 'exact', c: 100 }); } },
      { q: 'For z = (ln 2, 0, 0), T = 1/2 and c = 0, what is the first probability?', answer: 2 / 3, tol: 0.000001, digits: 6,
        explain: 'Dividing by 1/2 gives (ln 4, 0, 0). The weights are (4, 1, 1), so the first share is 4/6 = 2/3.', reveal(api) { api.set({ ...base, stage: 7, example: 'exact', T: 0.5 }); } }
    ]
  });
})();
