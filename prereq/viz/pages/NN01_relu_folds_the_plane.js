/* NN01 uses ReLU here; the later laboratory section uses tanh. No training is performed. */
(function () {
  'use strict';
  const C = Viz.colors, corners = [[0, 0], [0, 1], [1, 0], [1, 1]], targets = [0, 1, 1, 0];
  const base = { stage: 1, mix: 0, w1: 1, w2: -1, b: 0, relu: true };
  const a1 = (s, x, y) => s.w1 * x + s.w2 * y + s.b;
  function hidden(s, x, y) { const a = [a1(s, x, y), y - x]; return s.relu ? a.map(v => Math.max(0, v)) : a; }
  const score = (s, x, y) => { const h = hidden(s, x, y); return h[0] + h[1] - 0.5; };
  function marker(p, x, y, target, ring) {
    if (target) p.path([[x, y + 0.065], [x - 0.06, y - 0.045], [x + 0.06, y - 0.045]], { close: true, color: C.orange, fill: C.orange, fillAlpha: 1, width: 1 });
    else p.dot(x, y, { color: C.teal, r: ring ? 10 : 5, ring: !!ring });
  }
  function axes(p, ox, lo, hi) {
    p.line(ox + lo, 0, ox + hi, 0, { color: C.dim, width: 1 });
    p.line(ox, lo, ox, hi, { color: C.dim, width: 1 });
    for (let k = Math.ceil(lo); k <= hi; k++) {
      p.line(ox + k, -0.025, ox + k, 0.025, { color: C.dim, width: 1 });
      p.line(ox - 0.025, k, ox + 0.025, k, { color: C.dim, width: 1 });
    }
  }
  const explore = api => api.set({ stage: 5, mix: 1 });
  Viz.page({
    view: { xmin: -0.7, xmax: 6.2, ymin: -1.65, ymax: 2.6, equal: true },
    state: { ...base },
    draw(p, s) {
      p.clear();
      if (s.stage >= 2 && s.relu) {
        const n = 28, step = 1.5 / n;
        for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
          const x = -0.25 + i * step, y = -0.25 + j * step, h = hidden(s, x + step / 2, y + step / 2);
          if (h[0] > 0) p.rect(x, y, step, step, { width: 0, fill: C.blue, fillAlpha: Math.min(0.65, h[0] * 0.26) });
          if (s.stage >= 3 && h[1] > 0) p.rect(x, y, step, step, { width: 0, fill: C.purple, fillAlpha: Math.min(0.65, h[1] * 0.26) });
        }
      }
      axes(p, 0, -0.35, 1.45);
      p.text('Input (x₁, x₂)', 0.5, 2.25, { color: C.dim, align: 'center' });
      if (s.stage === 1) {
        p.line(0, 0, 1, 1, { color: C.dim, dash: [4, 4], width: 1 });
        p.line(0, 1, 1, 0, { color: C.dim, dash: [4, 4], width: 1 });
      }
      if (s.stage >= 2) p.segments(MathX.contourSegments((x, y) => a1(s, x, y), 0, -0.25, 1.25, -0.25, 1.25, 18), { color: C.blue, width: 3 });
      if (s.stage >= 3) p.line(-0.25, -0.25, 1.25, 1.25, { color: C.purple, dash: [5, 6], width: 2 });
      corners.forEach(([x, y], i) => {
        marker(p, x, y, targets[i], false);
        p.text('' + x + y, x, y, { dx: x ? 10 : -10, dy: y ? -12 : 16, align: x ? 'left' : 'right', size: 12, color: targets[i] ? C.orange : C.teal });
      });
      if (s.stage < 4) return;
      axes(p, 4, -1.35, 1.9);
      p.text('Hidden (h₁, h₂)', 4.2, 2.25, { color: C.dim, align: 'center' });
      if (s.stage >= 5) {
        p.line(2.7, 1.8, 5.85, -1.35, { color: C.yellow, width: 2 });
        p.text('h₁ + h₂ = 0.5', 5.85, -1.35, { dy: 22, align: 'right', color: C.yellow, size: 12 });
      }
      corners.forEach(([x, y], i) => {
        const h = hidden(s, x, y), u = MathX.lerp(x, h[0], s.mix), v = MathX.lerp(y, h[1], s.mix);
        if (s.mix < 1) p.line(4 + x, y, 4 + h[0], h[1], { color: C.dim, alpha: 0.4, width: 1, dash: [3, 4] });
        marker(p, 4 + u, v, targets[i], i === 3);
      });
      const first = hidden(s, 0, 0), last = hidden(s, 1, 1);
      if (s.mix === 1 && Math.hypot(first[0] - last[0], first[1] - last[1]) < 1e-8)
        p.text('00 + 11 coincide', 4.2, 1.7, { align: 'center', size: 12, color: C.teal });
    },
    readouts: [
      { label: 'unit 1: (w₁,w₂), b', value: s => '(' + Viz.fmt(s.w1, 2) + ', ' + Viz.fmt(s.w2, 2) + '), ' + Viz.fmt(s.b, 2) },
      { label: 'unit 2: weights, bias', value: () => '(−1, 1), 0' },
      ...corners.map(([x, y]) => ({ label: '(' + x + ',' + y + ') → (h₁,h₂); score', value: s => {
        const h = hidden(s, x, y); return '(' + Viz.fmt(h[0], 2) + ', ' + Viz.fmt(h[1], 2) + '); ' + Viz.fmt(score(s, x, y), 2);
      } })),
      { label: 'correct XOR labels / 4', value: s => String(corners.filter(([x, y], i) => Number(score(s, x, y) >= 0) === targets[i]).length) + ' / 4' },
      { label: 'hidden activation', value: s => s.relu ? 'ReLU: max(0, a)' : 'none: h = a' }
    ],
    steps: [
      { title: 'Can new features separate XOR?', see: 'Teal circles mark target 0 and orange triangles mark target 1 at the binary input corners. The grey diagonals cross: their endpoints are the two classes, so no single line separates these input points. Can a nonlinear hidden layer move them to positions that a line separates?',
        say: 'X O R cannot be separated by a single line in the input plane.', enter(api) { api.set({ ...base }); } },
      { title: 'One unit keeps one side', see: 'The blue line is x₁ − x₂ = 0, the zero score of the first hidden unit. Blue shading shows h₁ = max(0, x₁ − x₂), with brightness increasing on the positive side as the output grows. For fixed nonzero weights, the output grows with perpendicular distance on that side; the other side has output zero.',
        say: 'The first feature keeps the positive part of x one minus x two.', enter(api) { api.set({ ...base, stage: 2 }); } },
      { title: 'The second unit keeps the other side', see: 'The dashed purple line is the second unit’s zero score, x₂ − x₁ = 0, and purple shading shows h₂ = max(0, x₂ − x₁). In the lesson these two lines coincide; their positive sides are opposite. Moving the first unit’s weights or bias can separate the lines and cut the plane into more regions.',
        say: 'The second feature keeps the positive part of x two minus x one.', enter(api) { api.set({ ...base, stage: 3 }); } },
      { title: 'Move into hidden coordinates', see: 'The right panel starts with copies of the inputs, then moves each to its hidden coordinates; both panels use the same unit length, and axis ticks are one unit apart. Teal still means target 0, orange still means target 1, and 00 labels input (0,0), with the other corner labels read the same way. The teal filled circle and ring merge at (0,0); orange reaches (0,1) and (1,0).',
        say: 'The hidden layer merges the agreeing inputs and keeps the differing inputs away from them.', enter(api) { api.set({ ...base, stage: 4 }); api.animate({ mix: 1 }, 2600, 'inOut'); } },
      { title: 'One line now separates the targets', see: 'The yellow line is h₁ + h₂ = 0.5 in the hidden plane. The score h₁ + h₂ − 0.5 is −0.5 for the merged teal points and 0.5 for both orange points. Predicting 1 for a nonnegative score now gives all four XOR labels.',
        say: 'A line separates these hidden features even though no line separates the original inputs.', enter(api) { api.set({ ...base, stage: 5, mix: 1 }); } },
      { title: 'Changing a parameter can spoil the rule', see: 'The first bias rises from 0 to 0.75, moving the blue line while the purple line and yellow output rule stay fixed. The teal hidden points move to (0.75,0) and cross the yellow line, so their score becomes 0.25 and their predicted label becomes 1. The chosen output rule now misclassifies both target-0 inputs; arbitrary hidden parameters do not guarantee a useful representation.',
        say: 'Representing the task requires the right parameters, not just the right number of units.', enter(api) { api.set({ ...base, stage: 5, mix: 1 }); api.animate({ b: 0.75 }, 2300, 'inOut'); } },
      { title: 'Remove the bend', see: 'Restore the lesson weights and remove ReLU: the right coordinates are now (x₁ − x₂, x₂ − x₁), with no activation shading on the left. Every hidden point has h₁ + h₂ = 0, so every score is −0.5 below the yellow threshold line. The two orange points are misclassified: stacking these affine maps has lost XOR.',
        say: 'Without the nonlinearity, the two hidden outputs cancel.', enter(api) { api.set({ ...base, stage: 5, mix: 1, relu: false }); } },
      { title: 'The representation changes the geometry', see: 'Restore ReLU and the lesson parameters: blue and purple mark the two hidden units, teal and orange mark the two target classes, and yellow marks the output boundary. Now h₁ + h₂ = |x₁ − x₂|, and the rule h₁ + h₂ − 0.5 ≥ 0 separates the binary targets. These hand-chosen parameters prove representational capacity; this picture does not run or prove training.',
        say: 'A nonlinear hidden representation can make a linear output rule sufficient.', enter(api) { api.set({ ...base, stage: 5, mix: 1 }); } }
    ],
    controls: [
      { key: 'w1', label: 'first unit: weight w₁', min: 0.5, max: 1, step: 0.05, change: explore },
      { key: 'w2', label: 'first unit: weight w₂', min: -1, max: -0.5, step: 0.05, change: explore },
      { key: 'b', label: 'first unit: bias b', min: -0.25, max: 0.75, step: 0.05, change: explore },
      { key: 'relu', label: 'apply ReLU to both hidden scores', type: 'check', change: explore }
    ],
    predict: [
      { q: 'Keep weights (1, −1), but set the first bias to 0.25. At input (1,1), what is h₁ after ReLU?', answer: 0.25, tol: 0.005, digits: 2,
        explain: 'The score is 1 − 1 + 0.25 = 0.25. ReLU keeps max(0, 0.25) = 0.25.', reveal(api) { api.set({ ...base, stage: 5, mix: 1, b: 0.25 }); } },
      { q: 'Remove ReLU, keep the lesson hidden weights and zero hidden biases, and keep output bias −0.5. What is the output score at input (1,0)?', answer: -0.5, tol: 0.005, digits: 2,
        explain: 'The hidden values are 1 − 0 = 1 and 0 − 1 = −1. Their sum plus the output bias is 1 + (−1) − 0.5 = −0.5.', reveal(api) { api.set({ ...base, stage: 5, mix: 1, relu: false }); } }
    ]
  });
})();
