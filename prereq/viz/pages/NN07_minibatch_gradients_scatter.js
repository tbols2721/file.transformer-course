/* NN07: the four hand-worked BCE rows; fixed sampling and a separate scalar counterexample. */
(function () {
  'use strict';
  const C = Viz.colors, rows = [[1, 1], [2, 1], [-1, 0], [3, 0]], all = [0, 1, 2, 3];
  const grad = (theta, ids) => {
    const gs = ids.map(i => { const [x, y] = rows[i], d = 1 / (1 + Math.exp(-(theta[0] * x + theta[1]))) - y; return [d * x, d]; });
    return [MathX.mean(gs.map(g => g[0])), MathX.mean(gs.map(g => g[1]))];
  };
  const loss = (w, b) => MathX.mean(rows.map(([x, y]) => { const z = w * x + b; return Math.max(z, 0) - y * z + Math.log1p(Math.exp(-Math.abs(z))); }));
  const per = all.map(i => grad([0, 0], [i])), full = grad([0, 0], all);
  const sigma2 = MathX.mean(per.map(g => (g[0] - full[0]) ** 2 + (g[1] - full[1]) ** 2));
  // Generate once. No random state changes while drawing or when moving backwards through steps.
  const rng = MathX.rng(707), samples = Array.from({ length: 192 }, () => {
    const replace = Array.from({ length: 16 }, () => Math.floor(4 * rng())), subset = all.slice();
    for (let j = 3; j > 0; j--) { const k = Math.floor((j + 1) * rng()); [subset[j], subset[k]] = [subset[k], subset[j]]; }
    return { replace, subset };
  });
  const count = s => MathX.clamp(Math.round(s.m), 1, s.scheme === 'subset' ? 4 : 16);
  const batches = s => samples.map(sample => sample[s.scheme].slice(0, count(s)));
  const cloud = s => batches(s).map(ids => grad([0, 0], ids));
  const expected = s => Math.sqrt(sigma2 / count(s) * (s.scheme === 'subset' ? (4 - count(s)) / 3 : 1));
  const measured = s => Math.sqrt(MathX.mean(cloud(s).map(g => (g[0] - full[0]) ** 2 + (g[1] - full[1]) ** 2)));
  const fmt = v => Viz.fmt(v, 6).replace(/-/g, '−'), vector = v => v.map(fmt).join(', ');
  function paths(eta) {
    const whole = MathX.gradientDescent((w, b) => grad([w, b], all), [0, 0], eta, 12), mini = [[0, 0]];
    for (let epoch = 0; epoch < 12; epoch++) {
      for (let j = 0; j < 4; j += 2) { const p = mini[mini.length - 1], g = grad(p, samples[epoch].subset.slice(j, j + 2)); mini.push(p.map((v, k) => v - eta / 2 * g[k])); }
    }
    return { whole, mini };
  }
  const contourBox = [-0.36, 0.74, -0.5, 0.22], levels = [0.67, 0.68, 0.70, 0.75, 0.85];
  const contours = levels.map(l => MathX.contourSegments(loss, l, ...contourBox, 60));
  const zoom = q => [2.5 * q[0] - 0.225, 2.5 * q[1] + 0.35]; // equal scale on both parameter axes
  const enter = (api, changes, motion) => { api.set({ mode: 'arrows', stage: 0, m: 1, batch: 0, scheme: 'replace', progress: 0, eta: 0.5, ...changes }); if (motion) api.animate(motion, 3500, 'inOut'); };
  Viz.page({
    view: { xmin: -1.25, xmax: 1.75, ymin: -1.02, ymax: 1.02, equal: true },
    state: { mode: 'arrows', stage: 0, m: 1, batch: 0, scheme: 'replace', progress: 0, eta: 0.5 },
    draw(p, s) {
      const bounds = p.bounds(), X = u => MathX.lerp(bounds.xmin, bounds.xmax, u), Y = u => MathX.lerp(bounds.ymin, bounds.ymax, u);
      const stage = MathX.clamp(Math.round(s.stage), 0, 4), batch = MathX.clamp(Math.round(s.batch), 0, samples.length - 1);
      p.clear();
      if (s.mode === 'scalar') {
        const xx = t => X(0.12 + 0.76 * (t - 0.45) / 1.1), progress = MathX.clamp(s.progress, 0, 2), rate = s.eta / 2;
        const forward = [1, 1 - rate, 1 + rate * rate], reverse = [1, 1 + rate, 1 - rate * rate];
        [[forward, C.orange, 0.65], [reverse, C.purple, 0.35]].forEach(([path, color, y]) => {
          p.line(xx(0.45), Y(y), xx(1.55), Y(y), { color: C.grid, width: 1 });
          p.dot(xx(1), Y(y), { color: C.yellow, r: 7, ring: true });
          for (let i = 0; i < 2; i++) { const t = MathX.clamp(progress - i, 0, 1); if (t > 0) p.arrow(xx(path[i]), Y(y), xx(MathX.lerp(path[i], path[i + 1], t)), Y(y), { color, width: 3 }); }
          p.dot(xx(progress < 1 ? MathX.lerp(path[0], path[1], progress) : MathX.lerp(path[1], path[2], progress - 1)), Y(y), { color, r: 5 });
        });
        p.text('ℓ1(θ) = θ²/2; ℓ2(θ) = (θ − 2)²/2', X(0.5), Y(0.91), { align: 'center', color: C.blue });
        p.text('yellow: full step stays at θ = 1', X(0.5), Y(0.81), { align: 'center', color: C.yellow });
        p.text('orange: row 1 then 2 → ' + fmt(forward[2]), X(0.5), Y(0.56), { align: 'center', color: C.orange });
        p.text('purple: row 2 then 1 → ' + fmt(reverse[2]), X(0.5), Y(0.26), { align: 'center', color: C.purple });
        p.text('θ → · both number lines use the same scale', X(0.5), Y(0.09), { align: 'center', color: C.dim, size: 12 });
        return;
      }
      if (s.mode === 'paths') {
        p.line(...zoom([contourBox[0], 0]), ...zoom([contourBox[1], 0]), { color: C.dim, width: 1 });
        p.line(...zoom([0, contourBox[2]]), ...zoom([0, contourBox[3]]), { color: C.dim, width: 1 });
        [-0.2, 0.2, 0.6].forEach(w => p.text(Viz.fmt(w, 1).replace('-', '−'), ...zoom([w, 0]), { color: C.dim, align: 'center', dy: 16, size: 11 }));
        [-0.4, -0.2].forEach(b => p.text(Viz.fmt(b, 1).replace('-', '−'), ...zoom([0, b]), { color: C.dim, align: 'right', dx: -8, size: 11 }));
        contours.forEach(c => p.segments(c.map(seg => seg.map(zoom)), { color: C.blue, width: 1, alpha: 0.4 }));
        const trajectory = paths(s.eta), t = MathX.clamp(s.progress, 0, 12);
        [[trajectory.whole, t, C.teal], [trajectory.mini, 2 * t, C.orange]].forEach(([path, progress, color]) => {
          const k = MathX.clamp(Math.floor(progress), 0, path.length - 1), tail = path[k], next = path[Math.min(k + 1, path.length - 1)];
          const end = tail.map((v, j) => MathX.lerp(v, next[j], progress - k));
          p.path(path.slice(0, k + 1).concat([end]).map(zoom), { color, width: 3 }); p.dot(...zoom(end), { color, r: 5 });
        });
        p.dot(...zoom([0, 0]), { color: C.yellow, r: 6, ring: true });
        p.text('blue: L_D(w, b) · horizontal w, vertical b', X(0.15), Y(0.91), { color: C.blue, size: 13 });
        p.text('teal: full batch · orange: batches of 2', X(0.15), Y(0.83), { color: C.text, size: 13 });
        p.text('epoch progress ' + Viz.fmt(t, 2) + ' · updates subtract the gradient', X(0.5), Y(0.09), { align: 'center', color: C.dim, size: 12 });
        return;
      }
      p.grid({ step: 0.5 }).axes({ ticks: false, xlabel: 'w', ylabel: 'b' });
      if (stage >= 4) cloud(s).forEach(g => p.dot(g[0], g[1], { color: C.orange, r: 2.5, alpha: 0.18 }));
      if (stage >= 1) per.forEach(g => p.arrow(0, 0, g[0], g[1], { color: C.blue, alpha: 0.3, width: 1.5 }));
      if (stage >= 3) { const g = grad([0, 0], batches(s)[batch]); p.arrow(0, 0, g[0], g[1], { color: C.orange, width: 3 }); p.dot(g[0], g[1], { color: C.orange, r: 6, ring: true }); }
      if (stage >= 2) p.arrow(0, 0, full[0], full[1], { color: C.yellow, width: 4 });
      p.dot(0, 0, { color: C.text, r: 4 });
      p.text('θ = (w, b) = (0, 0)', 0, 0, { dy: 23, color: C.text, align: 'center', size: 12 });
      p.text('arrows show +gradient at true scale', X(0.5), Y(0.91), { align: 'center', color: C.dim, size: 13 });
      if (stage >= 2) p.text('yellow: ∇L_D = (−1/8, 0)', X(0.5), Y(0.81), { align: 'center', color: C.yellow, size: 13 });
      p.text(s.scheme === 'replace' ? 'independent uniform draws; repeats allowed' : 'uniform subsets; at m = 4 every batch is the dataset', X(0.5), Y(0.09), { align: 'center', color: C.dim, size: 12 });
    },
    readouts: [
      { label: 'counts, rows 1–4', value: s => { const ids = batches(s)[MathX.clamp(Math.round(s.batch), 0, samples.length - 1)]; return s.mode === 'arrows' ? all.map(i => ids.filter(j => j === i).length).join(', ') : '—'; } },
      { label: '∇L_B', value: s => s.mode === 'arrows' ? vector(cloud(s)[MathX.clamp(Math.round(s.batch), 0, samples.length - 1)]) : '—' },
      { label: 'scatter m', value: s => s.mode === 'arrows' ? count(s) : '—' },
      { label: 'predicted RMS', value: s => s.mode === 'arrows' ? fmt(expected(s)) : '—' },
      { label: 'measured RMS', value: s => s.mode === 'arrows' ? fmt(measured(s)) : '—' },
      { label: 'full end', value: s => s.mode === 'paths' ? vector(paths(s.eta).whole[12]) : s.mode === 'scalar' ? '1' : '—' },
      { label: 'batch end', value: s => s.mode === 'paths' ? vector(paths(s.eta).mini[24]) : s.mode === 'scalar' ? fmt(1 + s.eta ** 2 / 4) : '—' }
    ],
    steps: [
      { title: 'Which direction does a batch estimate?', see: 'The white point is θ = (w, b) = (0, 0) for the lesson’s logistic model z = wx + b; horizontal is w and vertical is b. The four rows (x, y), in order, are (1, 1), (2, 1), (−1, 0), (3, 0). How can different rows suggest different gradients at the same point?', say: 'I fix the parameters before comparing the gradients of different examples.', enter(api) { enter(api, {}); } },
      { title: 'Each row supplies an arrow', see: 'Each faint blue arrow is one row’s gradient ((p − y)x, p − y), drawn from the fixed parameter point. Here every probability is 1/2. Arrows show the positive gradient at its true scale; a descent update will go the other way.', say: 'the gradient of one example has a weight entry and a bias entry.', enter(api) { enter(api, { stage: 1 }); } },
      { title: 'Average the arrows', see: 'The bold yellow arrow is the full gradient (−1/8, 0). The bias entries cancel, while the weight entries sum to −1/2 and are divided by 4. The mean can be much shorter than each input arrow.', say: 'the gradient of the dataset mean is the mean of the per example gradients.', enter(api) { enter(api, { stage: 2 }); } },
      { title: 'Pick a minibatch', see: 'The orange arrow averages the selected rows; their counts are shown below in row order. These are independent uniform draws with replacement, so a row may repeat. Use Next batch to move through fixed seeded draws; each selected arrow can miss the yellow target.', say: 'a random batch is an estimate of the full gradient at these fixed parameters.', enter(api) { enter(api, { stage: 3, m: 2 }); } },
      { title: 'Grow the batch, watch the cloud', see: 'Faint orange dots are the tips of 192 sampled batch means, all evaluated at the same parameters. Here σ is the root mean square distance for one draw, abbreviated RMS. Watch the number of independent draws grow from 1 to 16; the predicted RMS distance falls by a factor of 4. The finite cloud need not shrink monotonically: its measured spread is shown beside σ/√m.', say: 'four times as many independent draws halves the root mean square noise.', enter(api) { enter(api, { stage: 4 }, { m: 16 }); } },
      { title: 'A subset needs a correction', see: 'Now draw different rows within each batch. As m grows from 1 to 4, all orange tips collapse onto the yellow tip. The predicted spread is σ/√m times √((4 − m)/3), which is zero for the full dataset.', say: 'sampling without replacement has less noise, and the full dataset has none.', enter(api) { enter(api, { stage: 4, scheme: 'subset' }, { m: 4 }); } },
      { title: 'Let the parameters move', see: 'Continue the same four-row BCE model on blue level curves of its mean loss, zooming both parameter axes by the same factor. Teal takes a full step of size η each epoch; orange takes two shuffled batches of 2, each with rate η/2, recomputing the gradient after the first. Over 12 epochs the paths differ, although the rows and total rate per epoch agree. This continuation illustrates the lesson’s fixed-parameter condition; it is not a convergence claim.', say: 'once the parameters move, the next batch gradient belongs to a new point.', enter(api) { enter(api, { mode: 'paths' }, { progress: 12 }); } },
      { title: 'The lesson’s exact counterexample', see: 'Switch to the lesson’s scalar losses ℓ1 = θ²/2 and ℓ2 = (θ − 2)²/2, starting at θ = 1. At η = 1/2 the yellow full step stays at 1; orange goes through 3/4 to 17/16, while purple goes through 5/4 to 15/16. The scalar example uses number lines because it has only one parameter. Thus ∇L_D is an average at fixed θ, but sequential updates need not equal a full step.', say: 'averaging gradients at one point is an identity; averaging steps along a changing path is a different procedure.', enter(api) { enter(api, { mode: 'scalar' }, { progress: 2 }); } }
    ],
    controls: [
      { key: 'm', label: 'scatter draws m (subsets cap at 4)', min: 1, max: 16, step: 1, change(api) { api.set({ mode: 'arrows', stage: 4 }); } },
      { key: 'scheme', label: 'scatter sampling', type: 'choice', options: [['replace', 'with replacement'], ['subset', 'without replacement']], change(api) { api.set({ mode: 'arrows', stage: 4 }); } },
      { type: 'button', label: 'Next batch', click(api) { api.set({ mode: 'arrows', stage: Math.max(3, api.state.stage), batch: (Math.round(api.state.batch) + 1) % samples.length }); } },
      { key: 'eta', label: 'path learning rate η', min: 0.05, max: 1, step: 0.05, digits: 2 }
    ],
    predict: [
      { q: 'Rows 1 and 2 have weight gradients −1/2 and −1. What is their batch mean weight gradient?', answer: -0.75, tol: 0.0005, digits: 2, explain: 'Add and divide by the actual batch size: (−1/2 − 1)/2 = −3/4.', reveal(api) { enter(api, { stage: 3, m: 2, scheme: 'subset', batch: samples.findIndex(a => a.subset.slice(0, 2).sort().join() === '0,1') }); } },
      { q: 'For the scalar example, η = 1/2. What is θ after row 1 then row 2, with rate η/2 for each?', answer: 17 / 16, tol: 0.00005, digits: 4, explain: 'θ1 = 1 − (1/4) × 1 = 3/4. Then θ2 = 3/4 − (1/4) × (3/4 − 2) = 17/16 = 1.0625.', reveal(api) { enter(api, { mode: 'scalar' }, { progress: 2 }); } }
    ]
  });
})();
