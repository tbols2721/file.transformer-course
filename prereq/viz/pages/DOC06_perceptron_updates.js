/* DOC06: preserve the lesson's separate alpha and mistake-driven fixtures. */
(function () {
  'use strict';
  const C = Viz.colors, M = [[1, 0, 1, 0], [0, 1, 1, 0]];
  const events = [[[1, 0, 1], 0], [[0, 1, 0], 1], [[1, 1, 0], 0], [[0, 0, 1], 0], [[1, 0, 0], 0], [[0, 1, 1], 1], [[1, 1, 1], 0], [[0, 1, 0], 1]];
  const points = [[0, 1], [2, 0], [0, 2], [2, 1], [1, 2], [3, 1]], labels = [1, -1, 1, -1, 1, -1];
  const xor = [[0, 0], [0, 1], [1, 0], [1, 1]], targets = [-1, 1, 1, -1], histories = { alpha: [], mistake: [] };
  let V = [0.5, 1, 0.25, 2];
  events.forEach(([x, y]) => {
    const before = V.slice(), raw = [x[0], x[1], +(x[0] + x[1] >= 1), x[2]], I = M.map(m => m.reduce((sum, v, j) => sum + v * raw[j] * V[j], 0));
    const free = I[0] === I[1] || Math.max(...I) <= 0 ? 'abstain' : String(I[0] > I[1] ? 0 : 1), delta = raw.map((v, j) => v * M[y][j]);
    V = V.map((v, j) => v + delta[j]); histories.alpha.push({ x, y, before, raw, scores: I, free, delta, after: V.slice() });
  });
  let w = [0, 0, 0], updates = 0;
  for (let t = 0; t < 18; t++) {
    const i = t % 6, x = [...points[i], 1], y = labels[i], before = w.slice(), score = w.reduce((sum, v, j) => sum + v * x[j], 0);
    const delta = x.map(v => y * score <= 0 ? y * v : 0); if (y * score <= 0) updates++;
    w = w.map((v, j) => v + delta[j]); histories.mistake.push({ x, y, before, raw: x, scores: [score], free: score === 0 ? 'boundary: mistake' : score > 0 ? '+1' : '−1', delta, after: w.slice(), name: 'ABCDEF'[i], updates });
  }
  const eventIndex = s => MathX.clamp(Math.round(s.event), 1, histories[s.rule].length) - 1, event = s => histories[s.rule][eventIndex(s)];
  const bits = s => xor[MathX.clamp(Math.round(s.input), 0, 3)], list = a => a.map(v => MathX.fmt(v, 2).replace('-', '−')).join(', ');
  const score = (s, p) => Math.cos(s.angle * Math.PI / 180) * (p[0] - 0.5) + Math.sin(s.angle * Math.PI / 180) * (p[1] - 0.5) + s.shift;
  const correct = s => xor.reduce((n, p, i) => n + +(targets[i] * score(s, p) > 1e-10), 0);
  const base = { mode: 'cell', input: 0, decision: false, rule: 'alpha', event: 1, blend: 1, angle: 45, shift: 0.35, proof: false };
  function enter(api, extra, target) { api.set(Object.assign({}, base, extra)); if (target) api.animate(target, 1800, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 10, ymin: 0, ymax: 6, equal: true, margin: 0 }, state: Object.assign({}, base),
    draw(p, s) {
      p.clear(); const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin;
      const X = u => b.xmin + W * u, Y = v => b.ymin + H * v;
      if (s.mode === 'cell') {
        const input = xor[MathX.clamp(Math.round(s.input), 0, 3)], z = -input[0] - input[1];
        [0, 1].forEach(i => {
          const y = i ? 0.25 : 0.75;
          p.text('x' + i + ' = ' + input[i], X(0.09), Y(y), { color: C.blue });
          p.arrow(X(0.19), Y(y), X(0.47), Y(0.5), { color: C.blue });
          p.text('× (−1)', X(0.30), Y(y), { color: C.dim, align: 'center', dy: i ? 15 : -15 });
        });
        p.rect(X(0.46), Y(0.40), W * 0.18, H * 0.20, { color: C.blue, fill: C.panel, fillAlpha: 1 });
        p.text('sum z = ' + z.toString().replace('-', '−'), X(0.55), Y(0.5), { color: C.blue, align: 'center' });
        p.text('threshold θ = 0', X(0.55), Y(0.84), { color: C.dim, align: 'center' });
        if (s.decision) { p.arrow(X(0.65), Y(0.5), X(0.78), Y(0.5), { color: C.yellow }); p.text(String(z).replace('-', '−') + ' ≥ 0: ' + (z >= 0 ? 'fires' : 'off'), X(0.80), Y(0.5), { color: C.yellow }); }
        p.text('fixed 00 detector', X(0.09), Y(0.10), { color: C.dim }); return;
      }
      if (s.mode === 'history') {
        // Clamp the animated presentation cursor before indexing either finite history.
        const t = MathX.clamp(Math.round(s.event), 1, histories[s.rule].length) - 1, e = histories[s.rule][t], alpha = s.rule === 'alpha';
        const baseY = alpha ? 0.17 : 0.48, scale = alpha ? 0.077 : 0.072;
        p.line(X(0.08), Y(baseY), X(0.92), Y(baseY), { color: C.dim });
        e.before.forEach((v, j) => {
          const x = 0.17 + j * (alpha ? 0.21 : 0.30), now = v + s.blend * e.delta[j];
          p.rect(X(x - 0.055), Y(baseY), W * 0.05, H * scale * v, { color: C.teal, fill: C.teal, fillAlpha: 0.5 });
          p.rect(X(x + 0.005), Y(baseY), W * 0.05, H * scale * now, { color: C.orange, fill: C.orange, fillAlpha: 0.5 });
          if (e.delta[j]) p.line(X(x + 0.03), Y(baseY + scale * v), X(x + 0.03), Y(baseY + scale * now), { color: C.yellow, width: 4 });
          p.text(alpha ? 'V' + j : ['w₁', 'w₂', 'b'][j], X(x), Y(0.08), { color: C.dim, align: 'center' });
          if (alpha) { p.dot(X(x), Y(0.87), { color: e.raw[j] ? C.blue : C.dim, r: e.raw[j] ? 6 : 2 }); if (e.delta[j]) p.dot(X(x), Y(0.87), { color: C.yellow, ring: true, r: 11 }); }
        });
        p.text((alpha ? 'alpha event ' : 'mistake-driven presentation ') + (t + 1), X(0.08), Y(0.96), { color: C.blue }); return;
      }
      const unit = Math.min(W * 0.55, H * 0.58), ox = X(0.5) - unit / 2, oy = Y(0.5) - unit / 2, at = v => [ox + unit * v[0], oy + unit * v[1]];
      const square = [[-0.2, -0.2], [1.2, -0.2], [1.2, 1.2], [-0.2, 1.2]], poly = [], crossings = [];
      square.forEach((a, i) => { const b2 = square[(i + 1) % 4], sa = score(s, a), sb = score(s, b2);
        if (sa >= 0) poly.push(a);
        if ((sa >= 0) !== (sb >= 0)) { const t = sa / (sa - sb), q = [MathX.lerp(a[0], b2[0], t), MathX.lerp(a[1], b2[1], t)]; poly.push(q); crossings.push(q); }
      });
      p.path(poly.map(at), { close: true, fill: C.yellow, fillAlpha: 0.08, width: 0 });
      p.path(square.map(at), { close: true, color: C.dim, width: 1 });
      if (crossings.length === 2) { const a = at(crossings[0]), b2 = at(crossings[1]); p.line(...a, ...b2, { color: C.yellow, width: 2 }); }
      xor.forEach((v, i) => { const [x, y] = at(v), good = targets[i] * score(s, v) > 1e-10;
        p.dot(x, y, { color: targets[i] > 0 ? C.teal : C.orange, r: 7 });
        if (!good) { p.line(x - unit * 0.035, y - unit * 0.035, x + unit * 0.035, y + unit * 0.035, { color: C.yellow }); p.line(x - unit * 0.035, y + unit * 0.035, x + unit * 0.035, y - unit * 0.035, { color: C.yellow }); }
        p.text('(' + v.join(',') + ') ' + (targets[i] > 0 ? '+1' : '−1'), x, y, { color: targets[i] > 0 ? C.teal : C.orange, dx: 12, dy: v[1] ? -16 : 16, size: 12 });
      });
      if (s.proof) { p.line(...at([0, 0]), ...at([1, 1]), { color: C.purple, dash: [4, 4] }); p.line(...at([0, 1]), ...at([1, 0]), { color: C.purple, dash: [4, 4] }); p.dot(...at([0.5, 0.5]), { color: C.purple }); }
      p.text('strictly correct: ' + correct(s) + ' / 4', X(0.08), Y(0.95), { color: C.yellow });
    },
    readouts: [
      { label: 'input / teacher', value: s => s.mode === 'cell' ? '(' + bits(s).join(',') + ')' : s.mode === 'history' ? '(' + event(s).x.join(',') + ') / ' + event(s).y : 'XOR: agree −1, differ +1' },
      { label: 'old score / decision', value: s => s.mode === 'history' ? list(event(s).scores) + ' / ' + event(s).free : s.mode === 'cell' ? 'z = ' + (-bits(s)[0] - bits(s)[1]) + '; θ = 0; use ≥' : 'positive side shaded; zero counts wrong' },
      { label: 'raw / forced activity (alpha only)', value: s => s.mode === 'history' && s.rule === 'alpha' ? event(s).raw.join(',') + ' / ' + event(s).delta.join(',') : '—' },
      { label: 'change Δ', value: s => s.mode === 'history' ? list(event(s).delta) : '—' },
      { label: 'teal before → orange after', value: s => s.mode === 'history' ? list(event(s).before) + ' → ' + list(event(s).before.map((v, j) => v + s.blend * event(s).delta[j])) : '—' },
      { label: 'mistake updates so far', value: s => s.mode === 'history' && s.rule === 'mistake' ? event(s).updates : '—', digits: 0 },
      { label: 'XOR raw-line scores: 00,01,10,11', value: s => s.mode === 'xor' ? list(xor.map(p => score(s, p))) : '—' },
      { label: 'fixed detector readout: 00,01,10,11', value: s => s.proof ? '−1, +1, +1, −1: all 4 correct' : 'see the final step' }
    ],
    steps: [
      { title: 'What can an update change?', see: 'Blue inputs feed the fixed 00 detector through weights −1 and −1. Its sum is compared with the grey threshold 0. Can changing stored output values solve a task that the input representation cannot separate?',
        say: 'the origin coefficients set the activity; the stored outgoing values are a different object.', enter(api) { enter(api, {}); } },
      { title: 'Equality fires the cell', see: 'At input (0,0), the origin sum is 0, so 0 ≥ 0 fires the yellow output. Move the input selector: the other bit pairs turn this detector off. The threshold rule includes equality.',
        say: 'zero is greater than or equal to zero, so the zero zero detector fires.', enter(api) { enter(api, { decision: true }); } },
      { title: 'Replay a teacher-forced alpha event', see: 'Teal bars are old stored values; orange bars rise to the new values, with yellow segments marking increments. Blue dots mark raw-active cells and yellow rings mark cells kept by teacher feedback. This history uses the lesson’s 8 three-bit events; the rule selector changes to its separate 6-point fixture for mistake-driven updates.',
        say: 'alpha increments cells that remain active after teacher feedback, even when the free response was correct.', enter(api) { enter(api, { mode: 'history', blend: 0 }, { blend: 1 }); } },
      { title: 'Read the free response before updating', see: 'At alpha event 3 the old scores are 3.75 and 4.25: free response 1 is wrong for teacher 0. Feedback keeps cells 0 and 2; their yellow increments change the same-input score difference from −0.5 to +0.5. Cell 1 is not decreased.',
        say: 'record the old free decision before teacher feedback changes activity and stored values.', enter(api) { enter(api, { mode: 'history', event: 3, blend: 0 }, { blend: 1 }); } },
      { title: 'Raw activity need not cause an increment', see: 'At alpha event 4, only cell 3 is raw-active, marked blue. It belongs to neither source set, so teacher feedback keeps no cell and no orange bar moves. The old scores tie at 0 and the free response abstains.',
        say: 'an active cell can be inhibited before reinforcement.', enter(api) { enter(api, { mode: 'history', event: 4, blend: 0 }, { blend: 1 }); } },
      { title: 'Replay the mistake-driven rule', see: 'Now the lesson’s planar points A through F repeat for 3 sweeps, giving 18 presentations. Teal and orange bars hold (w₁,w₂,b); negative values extend below the grey zero line, and yellow segments mark changes. Only y s ≤ 0 triggers w ← w + y x; the run finishes at (−3,4,1) after 5 updates.',
        say: 'a mistake-driven update uses the label times the augmented input, and a zero score counts as a mistake.', enter(api) { enter(api, { mode: 'history', rule: 'mistake' }, { event: 18 }); } },
      { title: 'Turn a line on raw XOR', see: 'Teal points have label +1, orange points label −1, and yellow crosses mark mistakes. Turn and shift the yellow boundary; the shaded side predicts +1, and points on the boundary count as wrong. These 4 raw XOR points never all have the correct strict sign.',
        say: 'no affine line strictly separates the two XOR classes.', enter(api) { enter(api, { mode: 'xor' }); } },
      { title: 'The obstruction is the representation', see: 'The purple diagonals meet at the same midpoint (1/2,1/2). An affine score there cannot be both positive, as the teal pair requires, and negative, as the orange pair requires. Fixed prefix detectors change the representation: weights (−1,−1,+1,+1) in detector order 00,11,01,10 classify all 4 corners correctly.',
        say: 'the raw affine score cannot separate XOR; detector features can.', enter(api) { enter(api, { mode: 'xor', proof: true }); } }
    ],
    controls: [
      { key: 'input', label: 'detector input: 0→00, 1→01, 2→10, 3→11', min: 0, max: 3, step: 1, change(api) { api.set({ mode: 'cell', decision: true, proof: false }); } },
      { key: 'rule', label: 'history rule and its lesson fixture', type: 'choice', options: [['alpha', 'alpha · eight three-bit events'], ['mistake', 'mistake-driven · six planar points']], change(api) { api.set({ mode: 'history', event: 1, blend: 1, proof: false }); } },
      { key: 'event', label: 'presentation (alpha clamps at 8; mistake at 18)', min: 1, max: 18, step: 1, change(api) { api.set({ mode: 'history', blend: 1, proof: false }); } },
      { key: 'angle', label: 'XOR line normal angle (degrees)', min: -180, max: 180, step: 1, change(api) { api.set({ mode: 'xor' }); } },
      { key: 'shift', label: 'XOR score offset at the midpoint', min: -1, max: 1, step: 0.01, change(api) { api.set({ mode: 'xor' }); } }
    ],
    predict: [
      { q: 'The 00 detector has weights (−1,−1) and threshold 0. At input (0,0), what activity bit does the ≥ rule return?', answer: 1, tol: 0.001, digits: 0,
        explain: 'The sum is −1 × 0 − 1 × 0 = 0. Since 0 ≥ 0, the activity is 1.', reveal(api) { enter(api, { decision: true }); } },
      { q: 'At alpha event 3, the old difference is −0.5. Teacher feedback adds 1 to cell 0 and 1 to the shared cell. What is the new difference I₀ − I₁?', answer: 0.5, tol: 0.001, digits: 1,
        explain: 'The shared increment cancels between the two scores. The difference is −0.5 + 1 = 0.5.', reveal(api) { enter(api, { mode: 'history', event: 3 }); } }
    ]
  });
})();
