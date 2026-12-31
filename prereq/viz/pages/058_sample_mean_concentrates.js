/* Lesson 058: one fixed simulation of independent Bernoulli(0.3) records. */
(function () {
  'use strict';
  const C = Viz.colors;
  const model = { p: 0.3, seed: 580, repeats: 20003, maxN: 200 };
  // Generate prefix-count histograms once; drawing never consumes random numbers.
  const data = (() => {
    const rng = MathX.rng(model.seed);
    const counts = Array.from({ length: model.maxN + 1 }, (_, n) => new Array(n + 1).fill(0));
    for (let r = 0; r < model.repeats; r++) {
      let k = 0;
      for (let n = 1; n <= model.maxN; n++) { k += rng() < model.p ? 1 : 0; counts[n][k]++; }
    }
    return Object.freeze(counts.map(row => Object.freeze(row)));
  })();
  const base = Object.assign({}, model, { n: 1, standardized: false, stretch: 0, band: false, normal: false });
  const size = s => Math.round(s.n), se = s => Math.sqrt(s.p * (1 - s.p) / size(s));
  const stats = s => {
    const n = size(s), row = data[n];
    const mean = row.reduce((sum, c, k) => sum + c * k / n, 0) / s.repeats;
    const variance = row.reduce((sum, c, k) => sum + c * (k / n - mean) ** 2, 0) / s.repeats;
    return { mean, sd: Math.sqrt(variance) };
  };
  const explore = api => api.set({ stretch: api.state.standardized ? 1 : 0, band: true, normal: api.state.standardized });

  Viz.page({
    view: { xmin: -0.6, xmax: 1.6, ymin: -0.2, ymax: 1 },
    state: Object.assign({}, base),
    draw(p, s) {
      const n = size(s), row = data[n], error = se(s), t = s.stretch;
      const scale = MathX.lerp(1, 1 / error, t), centre = (1 - t) * s.p;
      const x = k => centre + scale * (k / n - s.p), width = scale / n;
      const occupied = row.map((c, k) => c ? k : -1).filter(k => k >= 0);
      const zlo = (occupied[0] / n - s.p - 0.5 / n) / error;
      const zhi = (occupied[occupied.length - 1] / n - s.p + 0.5 / n) / error;
      const xmin = MathX.lerp(-0.6, Math.min(-4.6, zlo - 0.25), t);
      const xmax = MathX.lerp(1.6, Math.max(4.6, zhi + 0.25), t);
      const heights = row.map(c => c / s.repeats / width), spread = error * scale;
      const peak = Math.max(...heights, s.normal ? MathX.normalPdf(centre, centre, spread) : 0);
      p.setView({ xmin, xmax, ymin: -0.30 * peak, ymax: 1.40 * peak });
      p.clear().axes({ ticks: false, ylabel: 'density', xlabel: t === 1 ? 'Zₙ' : t === 0 ? 'sample mean X̄ₙ' : 'rescaling the mean' });
      heights.forEach((h, k) => { if (h > 0) p.rect(x(k) - width / 2, 0, width, h, { fill: C.blue, fillAlpha: 0.70, width: 0 }); });
      if (s.normal) p.fn(v => MathX.normalPdf(v, centre, spread), { from: xmin + 0.1, to: xmax - 0.1, color: C.pink, width: 2 });
      p.text('blue: one fixed simulation', xmin, peak * 1.30, { color: C.blue, size: 12 });
      if (s.normal) p.text('pink: normal approximation', xmin, peak * 1.20, { color: C.pink, size: 12 });
      if (s.band) {
        p.line(centre, 0, centre, peak * 1.05, { color: C.yellow, width: 1, dash: [4, 4] });
        p.text(t === 1 ? 'mean 0' : 'μ', centre, peak * 1.05, { color: C.yellow, dy: -10, align: 'center', size: 12 });
        p.line(centre - spread, -0.16 * peak, centre + spread, -0.16 * peak, { color: C.yellow, width: 3 });
        p.text(t === 1 ? '± 1' : '± σ/√n', centre, -0.16 * peak, { color: C.yellow, dy: 17, align: 'center', size: 12 });
      }
      const ticks = t === 1 ? [-3, 0, 3] : t === 0 ? [0, 0.3, 1] : [];
      ticks.forEach(v => p.text(String(v).replace('-', '−'), v, 0, { color: C.dim, dy: 15, size: 11, align: 'center' }));
    },
    readouts: [
      { label: 'draws per record n', value: size, digits: 0 },
      { label: 'fixed repetitions', value: s => s.repeats, digits: 0 },
      { label: 'fixed seed (MathX.rng)', value: s => s.seed, digits: 0 },
      { label: 'population mean μ = p', value: s => s.p, digits: 6 },
      { label: 'mean of simulated means', value: s => stats(s).mean, digits: 6 },
      { label: 'sd of simulated means (divisor: repetitions)', value: s => stats(s).sd, digits: 6 },
      { label: 'theory: σ/√n', value: se, digits: 6 },
      { label: 'mean of simulated Zₙ', value: s => (stats(s).mean - s.p) / se(s), digits: 6 },
      { label: 'sd of simulated Zₙ', value: s => stats(s).sd / se(s), digits: 6 }
    ],
    steps: [
      { title: 'What does averaging change?', see: 'The blue histogram starts with n = 1: each record is a Bernoulli draw, either 0 or 1, with P(1) = 0.3. What changes if we average more independent draws per record? This is one simulation with fixed seed 580 and 20003 repetitions, generated once; each n uses the same records’ prefixes.',
        say: 'each repetition gives one mean, and the histogram collects those means.', enter(api) { api.set(base); } },
      { title: 'Average a few draws', see: 'Watch n grow to 5 while the Bernoulli probability stays at 0.3. The blue histogram has bins centred at the possible averages k/n, each of width 1/n; height is fraction per unit width, so total bar area is 1. The bins extend half a bin beyond possible averages, and the vertical axis refits to their density heights.',
        say: 'a histogram of means describes repetitions of the whole averaging experiment.',
        enter(api) { api.set(base); api.animate({ n: 5 }, 1500, 'inOut'); } },
      { title: 'The spread follows the square-root law', see: 'The yellow line marks μ = 0.3; the span below the axis reaches σ/√n to either side. As n grows to 30, the blue histogram narrows around that fixed mean. Here σ² = 0.3 × 0.7 = 0.21, so the theoretical standard error is √(0.21/n).',
        say: 'independent averaging divides the variance by the sample size.',
        enter(api) { api.set(Object.assign({}, base, { n: 5, band: true })); api.animate({ n: 30 }, 1800, 'inOut'); } },
      { title: 'More draws, the same repetitions', see: 'Now n grows to 200, with no new random data generated. The yellow standard-error span shrinks to √(0.21/200), approximately 0.032404, on the same horizontal scale. The blue histogram concentrates, but neither a single record’s error nor the measured spread must fall at every increment of n.',
        say: 'the law of large numbers concerns the probability of a fixed-size error.',
        enter(api) { api.set(Object.assign({}, base, { n: 30, band: true })); api.animate({ n: 200 }, 2600, 'inOut'); } },
      { title: 'Change units, keeping every record', see: 'The horizontal coordinates change to Zₙ = √n(X̄ₙ − μ)/σ. The yellow population centre moves to 0 and its standard-error span becomes one unit each side. Blue heights shrink as bin widths grow, preserving each bin’s probability; simulated centre and spread need not be exactly 0 and 1.',
        say: 'subtract the population mean, then divide by the standard deviation of the average.',
        enter(api) { api.set(Object.assign({}, base, { n: 200, standardized: true, band: true })); api.animate({ stretch: 1 }, 2200, 'inOut'); } },
      { title: 'A small sample is not a normal law', see: 'Keep the standardized axis but return to n = 5. The pink curve is the standard normal density, with mean 0 and variance 1; the blue histogram is still coarse and skewed. These finite Bernoulli averages are discrete, so a normal density is an approximation, not their exact law.',
        say: 'standardizing a small sample does not make its law normal.',
        enter(api) { api.set(Object.assign({}, base, { n: 5, standardized: true, stretch: 1, band: true, normal: true })); } },
      { title: 'Watch the standardized shape settle', see: 'With the pink standard normal density fixed, n grows from 5 to 200. The blue histogram approaches a bell shape while its population spread stays one on this axis. The CLT for independent, identically distributed draws with finite positive variance is a limit statement about distribution functions, not exact equality of finite histograms.',
        say: 'after standardization, the shape approaches the standard normal law.',
        enter(api) { api.set(Object.assign({}, base, { n: 5, standardized: true, stretch: 1, band: true, normal: true })); api.animate({ n: 200 }, 3000, 'inOut'); } },
      { title: 'Concentration and shape answer different questions', see: 'The yellow span stays at one standard unit and the pink density remains a comparison. For this iid Bernoulli model, Var(X̄ₙ) = σ²/n; the CLT describes Zₙ = √n(X̄ₙ − μ)/σ as n grows. Toggle the axis to separate narrowing in original units from the limiting shape; one fixed simulation proves neither theorem nor tail accuracy.',
        say: 'the raw mean concentrates, while its standardized error approaches a fixed law.',
        enter(api) { api.set(Object.assign({}, base, { n: 200, standardized: true, stretch: 1, band: true, normal: true })); } }
    ],
    controls: [
      { key: 'n', label: 'draws per record n', min: 1, max: 200, step: 1, change: explore },
      { key: 'standardized', label: 'use Zₙ = √n(X̄ₙ − μ)/σ', type: 'check', change: explore }
    ],
    predict: [
      { q: 'For Bernoulli(0.3) draws at n = 100, what is the theoretical standard deviation of the mean?', answer: Math.sqrt(0.21 / 100), tol: 0.00005, digits: 6,
        explain: 'One draw has variance 0.3 × 0.7 = 0.21. The mean has standard deviation √(0.21/100), approximately 0.045826.',
        reveal(api) { api.set(Object.assign({}, base, { n: 100, band: true })); } },
      { q: 'Starting at n = 25, what sample size halves the theoretical standard error, with the same independent draw law?', answer: 100, tol: 0.01, digits: 0,
        explain: 'Since the standard error is σ/√n, halving it requires four times as many draws: 4 × 25 = 100.',
        reveal(api) { api.set(Object.assign({}, base, { n: 25, band: true })); api.animate({ n: 100 }, 2000, 'inOut'); } }
    ]
  });
})();
