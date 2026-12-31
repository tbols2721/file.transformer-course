/* NN03: compute the XOR training runs locally, then replay immutable snapshots. */
(function () {
  'use strict';
  const C = Viz.colors, XOR = [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], RATE = 0.5, LAST = 4000, EVERY = 20;
  const sigmoid = z => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  function forward(p, x, y) {
    const h = Array.from({ length: 4 }, (_, j) => Math.tanh(p[8 + j] + p[2 * j] * x + p[2 * j + 1] * y));
    return { h, z: h.reduce((v, a, j) => v + p[12 + j] * a, p[16]) };
  }
  function lossGradient(p) {
    const g = Array(17).fill(0), probabilities = []; let loss = 0;
    XOR.forEach(([x, y, target]) => {
      const f = forward(p, x, y), q = sigmoid(f.z), delta = (q - target) / 4;
      probabilities.push(q); loss += (Math.max(f.z, 0) - f.z * target + Math.log1p(Math.exp(-Math.abs(f.z)))) / 4;
      g[16] += delta;
      f.h.forEach((h, j) => { const dh = delta * p[12 + j] * (1 - h * h);
        g[12 + j] += delta * h; g[8 + j] += dh; g[2 * j] += dh * x; g[2 * j + 1] += dh * y; });
    });
    return { loss, g, probabilities, correct: probabilities.reduce((n, q, i) => n + (Number(q >= 0.5) === XOR[i][2] ? 1 : 0), 0) };
  }
  function train(seed) {
    const rng = MathX.rng(Number(seed));
    let p = seed === 'zero' ? Array(17).fill(0) : Array.from({ length: 8 }, () => (2 * rng() - 1) / Math.sqrt(2)).concat(Array(4).fill(0), Array.from({ length: 4 }, () => (2 * rng() - 1) / 2), [0]);
    const frames = [];
    for (let step = 0; step <= LAST; step++) {
      const d = lossGradient(p);
      if (step % EVERY === 0) frames.push({ step, p: p.slice(), loss: d.loss, probabilities: d.probabilities, correct: d.correct });
      if (step < LAST) p = p.map((v, i) => v - RATE * d.g[i]);
    }
    return frames;
  }
  // A seed changes initialization only. No randomness is consumed after these fixed runs are built.
  const runs = { '0': train('0'), '1': train('1'), zero: train('zero') };
  const index = s => MathX.clamp(Math.round(s.step / EVERY), 0, LAST / EVERY), frames = s => runs[s.seed] || runs['0'];
  const current = s => frames(s)[index(s)];
  const initial = { seed: '0', step: 0, boundary: false, loss: false, playing: false };
  function start(api, values, target) { api.set(Object.assign({}, initial, values)); if (target) api.animate(target, 3200, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: initial,
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin, f = current(s);
      const xx = x => b.xmin + x * W, yy = y => b.ymin + y * H;
      const text = (v, x, y, color = C.text, size = 13, align = 'center') => p.text(v, xx(x), yy(y), { color, size, align });
      const dx = x => 0.12 + 0.80 * (x + 0.25) / 1.5, dy = y => 0.46 + 0.42 * (y + 0.25) / 1.5;
      const probability = (x, y) => sigmoid(forward(f.p, x, y).z);
      if (s.boundary) {
        const n = 24, width = 1.5 / n;
        for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
          const x = -0.25 + i * width, y = -0.25 + j * width, q = probability(x + width / 2, y + width / 2);
          p.rect(xx(dx(x)), yy(dy(y)), 0.80 * W / n, 0.42 * H / n, { fill: q >= 0.5 ? C.orange : C.teal, fillAlpha: 0.06 + 0.22 * Math.abs(2 * q - 1), width: 0 });
        }
        const segments = MathX.contourSegments(probability, 0.5, -0.25, 1.25, -0.25, 1.25, 64);
        p.segments(segments.map(g => g.map(([x, y]) => [xx(dx(x)), yy(dy(y))])), { color: C.blue, width: 2.5 });
      }
      p.rect(xx(0.12), yy(0.46), 0.80 * W, 0.42 * H, { color: C.dim, width: 1 });
      [0, 1].forEach(v => { p.line(xx(dx(v)), yy(0.46), xx(dx(v)), yy(0.88), { color: C.grid, width: 1 });
        p.line(xx(0.12), yy(dy(v)), xx(0.92), yy(dy(v)), { color: C.grid, width: 1 }); });
      XOR.forEach(([x, y, target]) => { p.dot(xx(dx(x)), yy(dy(y)), { color: target ? C.orange : C.teal, r: 7, ring: !target }); });
      text(s.boundary ? s.seed === 'zero' ? 'p = 0.5 everywhere: the whole plane is the level set' : 'blue boundary: p = 0.5; shaded colour is predicted class' : 'XOR: teal rings are class 0; orange dots are class 1', 0.52, 0.94, C.blue, 12);
      text('x₁: 0 → 1', 0.52, 0.425, C.dim, 12); text('x₂', 0.055, 0.67, C.dim, 12);
      text('0', 0.10, dy(0), C.dim, 11); text('1', 0.10, dy(1), C.dim, 11);
      if (!s.loss) return;
      const lx = t => 0.12 + 0.80 * t / LAST, ly = L => 0.11 + 0.22 * (Math.log10(L) + 4) / 4;
      [1, 0.01, 0.0001].forEach(L => { p.line(xx(0.12), yy(ly(L)), xx(0.92), yy(ly(L)), { color: C.grid, width: 1 }); text(String(L), 0.10, ly(L), C.dim, 10, 'right'); });
      p.line(xx(0.12), yy(ly(0.03)), xx(0.92), yy(ly(0.03)), { color: C.dim, dash: [3, 4], width: 1 });
      p.path(frames(s).slice(0, index(s) + 1).map(a => [xx(lx(a.step)), yy(ly(a.loss))]), { color: C.blue, width: 2 });
      p.line(xx(lx(f.step)), yy(0.11), xx(lx(f.step)), yy(0.33), { color: C.yellow, width: 1 });
      p.dot(xx(lx(f.step)), yy(ly(f.loss)), { color: C.yellow, r: 5 });
      text('mean loss (log scale); dashed threshold 0.03', 0.52, 0.365, C.dim, 12);
      text('updates: 0 → 4000; yellow marker = ' + f.step, 0.52, 0.06, C.yellow, 12);
    },
    readouts: [
      { label: 'completed full-batch updates', value: s => current(s).step, digits: 0 },
      { label: 'mean loss', value: s => current(s).loss, digits: 6 },
      { label: 'p in order 00, 01, 10, 11', value: s => current(s).probabilities.map(v => Viz.fmt(v, 6)).join(', ') },
      { label: 'correct training cases', value: s => current(s).correct + ' / 4' },
      { label: 'success: 4 correct and loss < 0.03', value: s => current(s).correct === 4 && current(s).loss < 0.03 ? 'yes' : 'no' },
      { label: 'initialization', value: s => s.seed === 'zero' ? 'all 17 parameters zero' : 'MathX.rng seed ' + s.seed + ' (different generator from Python Random)' }
    ],
    steps: [
      { title: 'Can the network separate the XOR corners?', see: 'Teal rings are the two class-zero rows; orange dots are the two class-one rows. The horizontal coordinate is x₁ and the vertical coordinate is x₂. These four points are all the training data; what will the boundary do as the network learns?', say: 'the opposite corners share a target, so a straight boundary cannot separate them.', enter(api) { start(api, {}); } },
      { title: 'Inspect the initialized network', see: 'The blue curve is where the predicted probability is 0.5; the shading shows the predicted class. The network has 2 inputs, 4 tanh units and 1 logit, with zero biases and weights scaled by incoming width. This page uses MathX.rng seeds, so its starting numbers differ from the lesson’s Python Random draws.', say: 'initialization fixes the first boundary before any training update.', enter(api) { start(api, { boundary: true, loss: true }); } },
      { title: 'Watch the early path', see: 'Replay the first 500 full-batch updates at learning rate 0.5. The blue boundary moves while the four data points stay fixed; the lower blue curve records mean loss and the yellow marker follows the current update. The loss axis is logarithmic, and the replay records the network every 20 updates.', say: 'each update changes the weights, and the new weights change the boundary.', enter(api) { start(api, { boundary: true, loss: true }, { step: 500 }); } },
      { title: 'Read the completed run', see: 'The replay reaches the lesson’s budget of 4000 updates. Read the four probabilities and the count of correct training cases below the picture; success also requires loss below the dashed 0.03 threshold. The boundary between these corners is a model prediction, with no held-out observations here to test it.', say: 'fitting the four training rows does not establish generalization between them.', enter(api) { start(api, { boundary: true, loss: true, step: 500 }, { step: 4000 }); } },
      { title: 'Change the seed, keep the protocol', see: 'Seed 1 now replays from its own starting weights. The architecture, data, learning rate and update budget stay fixed. Compare the boundary’s path with seed 0 using the seed choice and replay slider; neither run is selected after looking at its result.', say: 'a different seed changes the path while the training protocol stays fixed.', enter(api) { start(api, { seed: '1', boundary: true, loss: true }, { step: 4000 }); } },
      { title: 'The failure: every weight starts at zero', see: 'Every parameter now starts at zero, so every probability stays at 0.5 and the entire plane is the level set; there is no separating curve. The loss trace is flat at ln 2 because the balanced XOR gradient is zero. No number of these updates can break that symmetry.', say: 'zero initialization stalls this balanced XOR network because every derivative is zero.', enter(api) { start(api, { seed: 'zero', boundary: true, loss: true }, { step: 4000 }); } },
      { title: 'Replay and read the record together', see: 'Return to seed 0 and use Play or the update slider to inspect the run. The blue boundary is p = 0.5, and the yellow marker identifies the same parameter snapshot on the loss curve. Read loss and probabilities together: a correct label alone does not measure confidence.', say: 'the record connects an update count, its weights, its loss, and its predictions.', enter(api) { start(api, { boundary: true, loss: true }); } }
    ],
    controls: [
      { key: 'step', label: 'completed updates (snapshots every 20)', min: 0, max: 4000, step: 20, change(api) { api.set({ boundary: true, loss: true, playing: false }); } },
      { key: 'seed', label: 'initialization; other settings stay fixed', type: 'choice', options: [['0', 'MathX.rng seed 0'], ['1', 'MathX.rng seed 1'], ['zero', 'all-zero failure']], change(api) { api.set({ step: 0, boundary: true, loss: true, playing: false }); } }
    ],
    tick(s, dt, api) { api.set({ step: s.step >= LAST ? 0 : Math.min(LAST, s.step + 300 * dt), boundary: true, loss: true }); },
    predict: [
      { q: 'With 2 inputs, 4 hidden units and 1 output, how many weights and biases does this network have?', answer: 17, tol: 0.01, digits: 0, explain: 'Count 2×4 input weights, 4 hidden biases, 4 output weights and 1 output bias. The sum is 8 + 4 + 4 + 1 = 17.', reveal(api) { start(api, { boundary: true, loss: true }); } },
      { q: 'At the all-zero start, every true-class probability is 0.5. What is the mean log loss over the four rows? Use a natural logarithm and round to six decimals.', answer: Math.log(2), tol: 0.0000005, digits: 6, explain: 'Each row has loss −ln(0.5) = ln 2. Averaging four equal losses gives ln 2, rounded to 0.693147.', reveal(api) { start(api, { seed: 'zero', boundary: true, loss: true, step: 4000 }); } }
    ]
  });
})();
