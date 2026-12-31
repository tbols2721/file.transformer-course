/* Lesson 074: the fixed threshold world; every rule sees the SAME observations. */
(function () {
  'use strict';
  const C = Viz.colors, order = [3, 2, 4, 1, 5], truth = [0.5, 0.375, 0.25, 0.375, 0.5], repeats = 256, limit = 400;
  const lesson = [[2, 0], [1, 0], [3, 1], [1, 0], [3, 0], [2, 0], [1, 0], [3, 0]];
  const loss = (theta, z) => Number(Number(z[0] >= theta) !== z[1]);
  const random = MathX.rng(74);
  // Immutable prefix counts: changing n never redraws the data, and rules share each observation.
  const samples = Array.from({ length: repeats }, () => {
    const counts = Array.from({ length: 5 }, () => [0]);
    for (let n = 1; n <= limit; n++) {
      const x = 1 + Math.floor(4 * random()), clean = Number(x >= 3), y = random() < 0.25 ? 1 - clean : clean;
      for (let j = 0; j < 5; j++) counts[j].push(counts[j][n - 1] + loss(j + 1, [x, y]));
    }
    return counts;
  });
  const base = { M: 1, n: 8, source: 'lesson', dots: false, bands: false, winner: false, histogram: false };
  const count = s => MathX.clamp(Math.round(s.M), 1, 5), size = s => s.source === 'lesson' ? 8 : MathX.clamp(Math.round(s.n), 8, limit);
  const active = s => order.slice(0, count(s)).sort((a, b) => a - b);
  const empirical = (s, batch) => s.source === 'lesson' ? truth.map((_, j) => MathX.mean(lesson.map(z => loss(j + 1, z)))) : samples[batch || 0].map(c => c[size(s)] / size(s));
  const winner = (s, risks) => active(s).reduce((a, b) => risks[b - 1] < risks[a - 1] ? b : a);
  const radius = s => Math.sqrt(Math.log(2 * count(s) / 0.05) / (2 * size(s)));
  function distribution(s) {
    const bins = Array(25).fill(0), gaps = [], fixed = [];
    for (let batch = 0; batch < repeats; batch++) {
      const risks = empirical(Object.assign({}, s, { source: 'seeded' }), batch), j = winner(s, risks) - 1, gap = risks[j] - truth[j];
      gaps.push(gap); fixed.push(risks[2] - truth[2]); bins[MathX.clamp(Math.floor((gap + 0.5) / 0.05), 0, 24)]++;
    }
    return { bins, mean: MathX.mean(gaps), fixed: MathX.mean(fixed) };
  }
  function enter(api, values, target) { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 2200, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1 }, state: Object.assign({}, base),
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, X = x => b.xmin + w * x, Y = y => b.ymin + h * y;
      // Counts and sample indices are rounded and clamped even during animations.
      const M = MathX.clamp(Math.round(s.M), 1, 5), n = MathX.clamp(Math.round(s.n), 8, limit);
      const state = Object.assign({}, s, { M, n }); p.clear();
      if (s.histogram) {
        const d = distribution(state), top = Math.max(...d.bins), gx = g => X(0.12 + 0.76 * (g + 0.5) / 1.25);
        p.line(X(0.12), Y(0.16), X(0.88), Y(0.16), { color: C.dim });
        d.bins.forEach((v, j) => { if (v) p.rect(gx(-0.5 + j * 0.05), Y(0.16), 0.76 * w * 0.048 / 1.25, 0.64 * h * v / top, { color: C.orange, fill: C.orange, fillAlpha: 0.5, width: 1 }); });
        p.line(gx(0), Y(0.16), gx(0), Y(0.84), { color: C.dim, dash: [3, 4] });
        p.line(gx(d.fixed), Y(0.16), gx(d.fixed), Y(0.84), { color: C.teal, dash: [7, 4] });
        p.line(gx(d.mean), Y(0.16), gx(d.mean), Y(0.84), { color: C.yellow, width: 3 });
        [-0.5, 0, 0.75].forEach(g => p.text(Viz.fmt(g, 2).replace('-', '−'), gx(g), Y(0.11), { align: 'center', color: C.dim }));
        p.text('R̂(ĥ) − R(ĥ): negative means optimistic', X(0.5), Y(0.05), { align: 'center', size: 13 });
        p.text('Orange counts across 256 seeded samples', X(0.5), Y(0.93), { align: 'center' });
        p.text('Top count: ' + top, X(0.12), Y(0.84), { color: C.dim, size: 12 });
        return;
      }
      const risks = empirical(state), selected = winner(state, risks), eps = radius(state), ry = v => Y(0.16 + 0.65 * v);
      for (const risk of [0, 0.5, 1]) {
        p.line(X(0.1), ry(risk), X(0.91), ry(risk), { color: C.grid, width: 1 });
        p.text(String(risk), X(0.07), ry(risk), { align: 'right', color: C.dim, size: 12 });
      }
      active(state).forEach(theta => {
        const x = 0.18 + 0.16 * (theta - 1), t = truth[theta - 1], e = risks[theta - 1];
        if (s.bands) p.rect(X(x - 0.045), ry(Math.max(0, t - eps)), 0.09 * w, 0.65 * h * (Math.min(1, t + eps) - Math.max(0, t - eps)), { color: C.purple, fill: C.purple, fillAlpha: 0.18, width: 1 });
        p.line(X(x - 0.035), ry(t), X(x + 0.035), ry(t), { color: C.blue, width: 3 });
        if (s.dots) {
          p.line(X(x), ry(t), X(x), ry(e), { color: C.dim, width: 1 });
          p.dot(X(x), ry(e), { color: theta === 3 ? C.teal : C.orange, r: 6 });
          if (s.winner && theta === selected) p.dot(X(x), ry(e), { color: C.yellow, ring: true, r: 11 });
        }
        p.text('h' + '₁₂₃₄₅'[theta - 1], X(x), Y(0.09), { color: theta === 3 ? C.teal : C.dim, align: 'center' });
      });
      p.text(s.source === 'lesson' ? 'The lesson’s eight observations; shared by every rule' : 'One seeded sample prefix; shared by every rule', X(0.5), Y(0.94), { align: 'center', size: 13 });
    },
    readouts: [
      { label: 'class size M; observations n', value: s => count(s) + '; ' + size(s) },
      { label: 'fixed h₃: R̂ − R', value: s => s.histogram ? 'see histogram means' : empirical(s)[2] - truth[2], digits: 6 },
      { label: 'max |R̂ − R| over H', value: s => s.histogram ? 'not shown' : Math.max(...active(s).map(t => Math.abs(empirical(s)[t - 1] - truth[t - 1]))), digits: 6 },
      { label: 'ERM winner (smallest θ breaks ties)', value: s => s.histogram ? 'selected anew in each sample' : 'h_' + winner(s, empirical(s)) },
      { label: 'winner: R̂; R', value: s => { if (s.histogram) return 'see histogram means'; const j = winner(s, empirical(s)) - 1; return Viz.fmt(empirical(s)[j], 6) + '; ' + Viz.fmt(truth[j], 6); } },
      { label: 'εₙ = √(ln(2M/δ)/(2n)); δ = 0.05', value: radius, digits: 6 },
      { label: 'sufficient n for excess α = 1/4', value: s => Math.ceil(32 * Math.log(2 * count(s) / 0.05)), digits: 0 },
      { label: 'histogram mean: selected; fixed h₃', value: s => s.histogram ? Viz.fmt(distribution(s).mean, 6) + '; ' + Viz.fmt(distribution(s).fixed, 6) : 'not shown' }
    ],
    steps: [
      { title: 'Name a rule before seeing data', see: 'The blue tick is the true risk of h₃, fixed before sampling: 1/4. It predicts one when the feature is at least three. How does judging the best-looking rule differ from judging this one rule?', say: 'Fix the rule before the sample is drawn.', enter(api) { enter(api, {}); } },
      { title: 'One sample estimates one risk', see: 'The teal dot adds the empirical risk of h₃ on the lesson’s eight observations. It lands on the blue tick because h₃ made 2 errors in 8 observations. This exact agreement is a feature of this sample, not a promise about the next one.', say: 'An empirical risk is an average on one sample.', enter(api) { enter(api, { dots: true }); } },
      { title: 'Look at more rules on the same sample', see: 'Add rules from the fixed list h₃, h₂, h₄, h₁, h₅; the graph displays them in threshold order. Blue ticks are true risks, teal is the h₃ sample dot, and orange dots are the other empirical risks. The largest absolute gap can stay the same or grow as the class expands; these gaps share data and need not be independent.', say: 'The uniform event must cover every rule in the declared class.', enter(api) { enter(api, { dots: true }, { M: 5 }); } },
      { title: 'Select the lowest empirical risk', see: 'The yellow ring marks ERM’s winner h₄; h₅ ties, so the smaller threshold wins. Its orange dot is at 1/8 while its blue tick is at 3/8. Its sample score is optimistic by 1/4, and its true excess over h₃ is 1/8.', say: 'The rule that wins on the sample can have benefited from luck.', enter(api) { enter(api, { M: 5, dots: true, winner: true }); } },
      { title: 'Pay for the whole fixed class', see: 'Purple bands extend εₙ around every blue risk tick, clipped to the possible risk range [0, 1]. Here B = 1 and δ = 0.05; the bands use M = 5 even though only one winner is reported. These wide bands show how little the bound promises from eight observations.', say: 'The confidence radius pays for every candidate, not only the winner.', enter(api) { enter(api, { M: 5, dots: true, winner: true, bands: true }); } },
      { title: 'Grow a seeded sample', see: 'Switch to one sample generated with a fixed seed, then grow its prefix from 8 to 200 observations. The dots move while the blue population risks stay fixed, and the purple radius shrinks to 0.115090 at the displayed precision. The guarantee uses the unrounded radius; slider changes are comparisons of fixed designs, not a rule for stopping on a favourable result.', say: 'More observations reduce the confidence radius for a fixed class.', enter(api) { enter(api, { M: 5, source: 'seeded', dots: true, winner: true, bands: true }, { n: 200 }); } },
      { title: 'Repeat the selection experiment', see: 'Orange bars count the chosen rule’s signed gap over 256 fixed seeded samples, each of size 8. The yellow line is their mean; the dashed teal line is the mean gap of the predeclared h₃, and grey marks zero. Selection shifts this histogram toward negative gaps; it does not make every selected gap negative.', say: 'Selecting a small empirical risk tends to select an optimistic estimate.', enter(api) { enter(api, { M: 5, source: 'seeded', histogram: true }); } },
      { title: 'Selecting a winner does not shrink the class', see: 'The same histogram keeps all candidates in the experiment. The event |R̂_S(h) − R(h)| ≤ εₙ must hold for every h in H before it is applied to ĥ(S). Calling the observed winner a new class of size one drops that premise; a fresh independent evaluation sample would be a different experiment.', say: 'Choosing one member of a fixed class is covered; choosing the class after seeing the sample is not.', enter(api) { enter(api, { M: 5, source: 'seeded', histogram: true }); } }
    ],
    controls: [
      { key: 'M', label: 'class size M (nested fixed candidate lists)', min: 1, max: 5, step: 1 },
      { key: 'n', label: 'observations n (switches to seeded data)', min: 8, max: 400, step: 1, change(api) { api.set({ source: 'seeded', dots: true }); } },
      { key: 'source', label: 'displayed sample', type: 'choice', options: [['lesson', 'lesson’s eight observations'], ['seeded', 'fixed seed, sample zero']], change(api) { api.set({ dots: true, histogram: false }); } },
      { key: 'bands', label: 'show the simultaneous confidence bands', type: 'check' },
      { key: 'histogram', label: 'show repeated ERM selection', type: 'check', change(api) { api.set({ source: 'seeded' }); } }
    ],
    predict: [
      { q: 'On the lesson’s sample, h₄ has empirical risk 1/8 and true risk 3/8. What is its signed gap R̂ − R?', answer: -0.25, tol: 0.001, digits: 3, explain: '1/8 − 3/8 = −2/8 = −1/4. The negative sign means optimism.', reveal(api) { enter(api, { M: 5, dots: true, winner: true }); } },
      { q: 'Hold M and δ fixed. If n grows from 50 to 200, by what factor is εₙ multiplied?', answer: 0.5, tol: 0.001, digits: 3, explain: 'The factor is √(50/200) = √(1/4) = 1/2.', reveal(api) { enter(api, { M: 5, n: 50, source: 'seeded', dots: true, bands: true }, { n: 200 }); } }
    ]
  });
})();
