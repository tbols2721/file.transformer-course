/* Lesson 056: add a Bernoulli trial by splitting and shifting probability. */
(function () {
  'use strict';
  const C = Viz.colors;
  const base = { n: 1, p: 1 / 3, split: false, travel: 0, moments: false, normal: false, dependent: false };
  const size = s => Math.round(s.n);
  const mass = (s, k) => s.dependent ? (k === 0 ? 1 - s.p : k === size(s) ? s.p : 0) : MathX.binomialPmf(size(s), k, s.p);
  const variance = s => size(s) * (s.dependent ? size(s) : 1) * s.p * (1 - s.p);
  const explore = api => api.set({ split: false, travel: 1, moments: true });
  const add = (api, n) => { api.set(Object.assign({}, base, { n, split: true })); api.animate({ travel: 1 }, 1800, 'inOut'); };

  Viz.page({
    view: { xmin: -1.2, xmax: 3.2, ymin: -0.2, ymax: 1 },
    state: Object.assign({}, base),
    draw(p, s) {
      const n = size(s), mu = n * s.p, sd = Math.sqrt(variance(s));
      const bars = Array.from({ length: n + 1 }, (_, k) => mass(s, k));
      const prev = Array.from({ length: n }, (_, k) => MathX.binomialPmf(n - 1, k, s.p));
      const normal = s.normal && !s.dependent && n >= 20 && sd > 0;
      const peak = Math.max(...bars, ...(s.split ? prev : []), normal ? MathX.normalPdf(mu, mu, sd) : 0);
      const xmin = Math.min(-1.2, mu - (normal ? 4 : 1) * sd - 1), xmax = Math.max(n + 1.2, mu + (normal ? 4 : 1) * sd + 1);
      p.setView({ xmin, xmax, ymin: -0.30 * peak, ymax: 1.40 * peak });
      p.clear().axes({ ticks: false, xlabel: 'success count k', ylabel: 'probability / density' });
      if (s.split && !s.dependent) {
        for (let k = 0; k < n; k++) {
          const stay = (1 - s.p) * prev[k], move = s.p * prev[k];
          if (stay > 0) p.rect(k - 0.4, 0, 0.8, stay, { fill: C.teal, fillAlpha: 0.75, width: 0 });
          const landing = k + 1 < n ? (1 - s.p) * prev[k + 1] : 0;
          if (move > 0) p.rect(k + s.travel - 0.4, MathX.lerp(stay, landing, s.travel), 0.8, move, { fill: C.orange, fillAlpha: 0.75, width: 0 });
        }
      } else bars.forEach((h, k) => { if (h > 0) p.rect(k - 0.4, 0, 0.8, h, { fill: C.blue, fillAlpha: 0.65, color: C.blue, width: n > 30 ? 0.4 : 0.8 }); });
      if (normal) p.fn(x => MathX.normalPdf(x, mu, sd), { from: xmin + 0.2, to: xmax - 0.2, color: C.pink, width: 2 });
      if (s.moments) {
        p.line(mu, 0, mu, peak * 1.05, { color: C.yellow, dash: [4, 4], width: 1 });
        p.text('np', mu, peak * 1.05, { color: C.yellow, dy: -10, align: 'center', size: 12 });
        if (sd > 0) {
          p.line(mu - sd, -peak * 0.16, mu + sd, -peak * 0.16, { color: C.yellow, width: 3 });
          p.text('± sd', mu, -peak * 0.16, { color: C.yellow, dy: 17, align: 'center', size: 12 });
        }
      }
      p.text('0', 0, 0, { color: C.dim, dy: 15, size: 11, align: 'center' });
      p.text(String(n), n, 0, { color: C.dim, dy: 15, size: 11, align: 'center' });
      p.text(s.split ? 'teal stays; orange adds a success' : s.dependent ? 'copies: only zero or all successes' : 'blue: Binomial(n, p)', xmin, peak * 1.30, { color: s.split ? C.teal : C.blue, size: 12 });
      if (s.normal) p.text(normal ? 'pink: normal approximation' : 'normal overlay needs independent trials, n ≥ 20, sd > 0', xmin, peak * 1.20, { color: C.pink, size: 11 });
    },
    readouts: [
      { label: 'n (target during a split)', value: size, digits: 0 },
      { label: 'p', value: s => s.p, digits: 6 },
      { label: 'E[S] = np', value: s => size(s) * s.p, digits: 6 },
      { label: 'Var(S): np(1 − p), or n²p(1 − p) for copies', value: variance, digits: 6 },
      { label: 'sd(S) = √Var(S)', value: s => Math.sqrt(variance(s)), digits: 6 },
      { label: 'P(S = 2) at target n', value: s => size(s) < 2 ? 0 : mass(s, 2), digits: 6 },
      { label: 'total target probability', value: s => Array.from({ length: size(s) + 1 }, (_, k) => mass(s, k)).reduce((a, b) => a + b, 0), digits: 6 }
    ],
    steps: [
      { title: 'How does a count grow?', see: 'The blue bars show one trial with p = 1/3: probability 2/3 at zero successes and 1/3 at one success. What happens to these probabilities when we add an independent trial? Bar heights are probabilities; their display widths leave gaps between counts.',
        say: 'one trial gives either zero successes or one success.', enter(api) { api.set(base); } },
      { title: 'Split each bar for the second trial', see: 'Each old bar splits into a teal share 1 − p that stays and an orange share p that moves one count right. At the end, stacked heights give the probabilities for n = 2. The orange share lands on the teal share already at its destination.',
        say: 'failure keeps the count and success adds one.', enter(api) { add(api, 2); } },
      { title: 'Repeat the same move', see: 'The same split takes the count from n = 2 to n = 3, keeping p = 1/3. At each destination k, add (1 − p)P(S₂ = k) from staying to pP(S₂ = k − 1) from moving. This weighted addition is the probability version of the recurrence behind Pascal’s triangle.',
        say: 'the new probability adds the ways to stay here and to arrive here.', enter(api) { add(api, 3); } },
      { title: 'Reach the lesson table', see: 'A further split reaches n = 4 with p = 1/3. The final heights at counts zero through four are 16/81, 32/81, 24/81, 8/81 and 1/81. In particular P(S = 2) = 8/27, approximately 0.296296.',
        say: 'six arrangements with two successes give a probability of eight over twenty-seven.', enter(api) { add(api, 4); } },
      { title: 'Mark the centre and the spread', see: 'The same final probabilities are now blue bars. The yellow dashed line marks np = 4/3, and the yellow span reaches one standard deviation √(8/9) to each side. The variance is 8/9, approximately 0.888889; a standard deviation is a spread, not a bound on possible counts.',
        say: 'the count has mean n times p and variance n times p times one minus p.',
        enter(api) { api.set(Object.assign({}, base, { n: 4, travel: 1, moments: true })); } },
      { title: 'Compare with a normal density', see: 'For this comparison p is fixed at 1/2 while n grows to 20, one of the lesson’s larger-count examples. The pink curve appears at n = 20: a normal density with the same mean and variance, used as an approximation to the blue masses on a unit count spacing. Density height is not a point probability, and the curves are not equal; the axes refit as n changes.',
        say: 'a normal density can approximate a binomial shape when both kinds of outcome are well represented.',
        enter(api) { api.set(Object.assign({}, base, { n: 4, p: 0.5, moments: true, normal: true })); api.animate({ n: 20 }, 2600, 'inOut'); } },
      { title: 'Copying a trial breaks the model', see: 'Now all 20 observations copy one fair trial, as in the lesson’s failure example. The blue bars move to counts 0 and 20 with probability 1/2 each; the mean stays 10, but the variance becomes 100 instead of 5. The normal overlay is removed because these dependent observations do not have the binomial law.',
        say: 'twenty copies of one trial do not count as twenty independent trials.',
        enter(api) { api.set(Object.assign({}, base, { n: 20, p: 0.5, moments: true, dependent: true })); } },
      { title: 'The recurrence needs independent trials', see: 'Independent trials return, and the blue bars cluster around the yellow mean again. With a shared p, P(S = k) = C(n,k)pᵏ(1 − p)ⁿ⁻ᵏ, E[S] = np and Var(S) = np(1 − p). Move p near an endpoint to see skew; at p = 0 or p = 1 the count is constant and no normal density with zero variance is drawn.',
        say: 'the binomial law counts independent trials with the same success probability.',
        enter(api) { api.set(Object.assign({}, base, { n: 20, p: 0.5, moments: true, normal: true })); } }
    ],
    controls: [
      { key: 'n', label: 'number of trials n', min: 1, max: 60, step: 1, change: explore },
      { key: 'p', label: 'success probability p', min: 0, max: 1, step: 0.01, digits: 4, change: explore },
      { key: 'normal', label: 'normal comparison (n ≥ 20)', type: 'check', change: explore },
      { key: 'dependent', label: 'copy one trial instead of independent trials', type: 'check', change: explore },
      { type: 'button', label: 'Replay the lesson: four trials, p = 1/3', click(api) { add(api, 4); } }
    ],
    predict: [
      { q: 'By hand, with n = 4 and p = 1/3, what is P(S = 2) as a decimal?', answer: () => MathX.binomialPmf(4, 2, 1 / 3), tol: 0.0005, digits: 6,
        explain: 'C(4,2) = 6 and each arrangement has probability (1/3)²(2/3)² = 4/81. Multiply: 6 × 4/81 = 8/27, approximately 0.296296.',
        reveal(api) { add(api, 4); } },
      { q: 'For 20 independent trials with p = 1/2, what is Var(S)?', answer: 5, tol: 0.005, digits: 6,
        explain: 'Add independent variances: np(1 − p) = 20 × (1/2) × (1/2) = 5.',
        reveal(api) { api.set(Object.assign({}, base, { n: 20, p: 0.5, moments: true, normal: true })); } }
    ]
  });
})();
