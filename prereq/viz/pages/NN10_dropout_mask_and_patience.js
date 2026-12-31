/* NN10: fixed activations and seeded masks; a separate, designed validation history. */
(function () {
  'use strict';
  const C = Viz.colors, H = Array(8).fill(2), values = [0.5, 0.4, 0.4, 0.45, 0.35];
  const random = MathX.rng(0), uniforms = Array.from({ length: 2000 }, () => H.map(() => random()));
  const integer = (x, lo, hi) => MathX.clamp(Math.round(x), lo, hi);
  const base = { panel: 'dropout', phase: 0, r: 0.5, n: 1, rescale: true, motion: 0, epoch: 1, patience: 2, restore: false };
  function enter(api, patch, target, ms) { api.set(Object.assign({}, base, patch)); if (target) api.animate(target, ms, 'inOut'); }
  function dropout(s) {
    const n = integer(s.n, 1, uniforms.length), scale = s.rescale ? 1 / s.r : 1;
    const mask = uniforms[n - 1].map(u => +(u < s.r));
    const average = H.map((h, j) => h * scale * uniforms.slice(0, n).reduce((v, row) => v + +(row[j] < s.r), 0) / n);
    return { n, mask, average, current: H.map((h, j) => h * mask[j] * scale) };
  }
  function history(s) {
    const limit = integer(s.epoch, 1, values.length), patience = integer(s.patience, 1, 4);
    let best = 0, bad = 0, epoch = 1;
    for (let i = 1; i < limit; i++) { epoch = i + 1; if (values[i] < values[best]) { best = i; bad = 0; } else bad++; if (bad >= patience) break; }
    return { epoch, best: best + 1, loss: values[best], bad, stopped: bad >= patience || epoch === values.length };
  }
  const vector = xs => xs.map(x => Viz.fmt(x, 3)).join(', ');
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: base,
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, X = u => b.xmin + u * w, Y = v => b.ymin + v * h;
      p.clear();
      if (s.panel === 'dropout') {
        const n = integer(s.n, 1, uniforms.length), d = dropout(Object.assign({}, s, { n })), top = 2 / s.r;
        const y = v => Y(0.16 + 0.65 * v / top), dx = 0.79 / H.length;
        p.line(X(0.1), y(0), X(0.93), y(0), { color: C.dim, width: 1 });
        [0, 2, top].filter((v, i, a) => a.indexOf(v) === i).forEach(v => p.text(Viz.fmt(v, 1), X(0.08), y(v), { color: C.dim, align: 'right' }));
        H.forEach((v, j) => {
          const x = 0.13 + j * dx;
          p.rect(X(x), y(0), dx * 0.26 * w, y(v) - y(0), { color: C.blue, fill: C.blue, fillAlpha: 0.25, width: 1.2 });
          if (s.phase >= 1) {
            const target = s.phase === 1 ? v * d.mask[j] : d.current[j], start = s.phase === 2 ? v * d.mask[j] : v;
            const now = s.phase >= 3 ? target : MathX.lerp(start, target, s.motion);
            if (now > 0) p.rect(X(x + dx * 0.31), y(0), dx * 0.26 * w, y(now) - y(0), { color: C.orange, fill: C.orange, fillAlpha: 0.5, width: 1 });
            else p.dot(X(x + dx * 0.44), y(0), { color: C.orange, r: 3 });
          }
          if (s.phase >= 3) p.line(X(x - dx * 0.05), y(d.average[j]), X(x + dx * 0.65), y(d.average[j]), { color: C.teal, width: 3 });
        });
        p.text('h: original', X(0.1), Y(0.93), { color: C.blue });
        if (s.phase >= 1) p.text(s.phase === 1 ? 'Mh: masked' : (s.rescale ? 'Mh/r: current mask' : 'Mh: no rescaling'), X(0.48), Y(0.93), { color: C.orange });
        p.text(s.phase >= 3 ? 'Teal ticks: mean of ' + n + ' masks' : 'Eight fixed activations; each h = 2', X(0.5), Y(0.07), { align: 'center', color: s.phase >= 3 ? C.teal : C.dim });
      } else {
        const epoch = integer(s.epoch, 1, values.length), t = history(Object.assign({}, s, { epoch }));
        const x = e => X(0.14 + 0.18 * (e - 1)), y = v => Y(0.2 + (v - 0.3) * 3);
        [0.35, 0.4, 0.5].forEach(v => { p.line(X(0.11), y(v), X(0.91), y(v), { color: C.grid, width: 1 }); p.text(Viz.fmt(v, 2), X(0.09), y(v), { color: C.dim, align: 'right' }); });
        p.path(values.slice(0, t.epoch).map((v, i) => [x(i + 1), y(v)]), { color: C.blue, width: 3 });
        values.slice(0, t.epoch).forEach((v, i) => p.dot(x(i + 1), y(v), { color: C.blue, r: 5 }));
        p.line(x(1), y(t.loss), x(t.epoch), y(t.loss), { color: C.yellow, dash: [4, 4], width: 1 });
        p.dot(x(t.best), y(t.loss), { color: C.yellow, r: 10, ring: true });
        if (t.stopped) p.line(x(t.epoch), Y(0.19), x(t.epoch), Y(0.85), { color: C.orange, dash: [5, 4], width: 2 });
        if (s.restore && t.stopped && t.best !== t.epoch) p.arrow(x(t.epoch), Y(0.26), x(t.best), Y(0.26), { color: C.yellow });
        p.text('Validation loss · observed checks only', X(0.5), Y(0.94), { align: 'center', color: C.blue });
        p.text('Epoch 1 → 5 (maximum budget)', X(0.5), Y(0.12), { align: 'center', color: C.dim });
        p.text('Yellow: best checkpoint', X(0.12), Y(0.04), { color: C.yellow, size: 12 });
        p.text(t.stopped ? 'Orange: stopped' : 'Continue', X(0.92), Y(0.04), { color: t.stopped ? C.orange : C.dim, align: 'right', size: 12 });
      }
    },
    readouts: [
      { label: 'h / r / E[Mh/r | h]', value: s => s.panel === 'dropout' ? '2 / ' + Viz.fmt(s.r, 2) + ' / 2' : '—' },
      { label: 'current M', value: s => s.panel === 'dropout' && s.phase >= 1 ? dropout(s).mask.join(' ') : '—' },
      { label: 'mean per unit', value: s => s.panel === 'dropout' && s.phase >= 3 ? vector(dropout(s).average) : '—' },
      { label: 'exact mean under chosen rescaling', value: s => s.panel === 'dropout' && s.phase >= 3 ? (s.rescale ? 2 : 2 * s.r) : '—', digits: 3 },
      { label: 'epoch / best epoch / bad checks', value: s => { const t = history(s); return s.panel === 'patience' ? t.epoch + ' / ' + t.best + ' / ' + t.bad : '—'; } },
      { label: 'best validation / status', value: s => { const t = history(s); return s.panel === 'patience' ? Viz.fmt(t.loss, 2) + ' / ' + (t.stopped ? (s.restore ? 'restore predictor ' + t.best : 'stopped') : 'continue') : '—'; } }
    ],
    steps: [
      { title: 'What changes when training uses randomness?', see: 'The blue bars are eight fixed activations, each h = 2, from the lesson. Can random masking preserve their mean, and can a validation rule choose a checkpoint without seeing the future?', say: 'a training rule must say what stays fixed and what may change.', enter(api) { enter(api, {}); } },
      { title: 'Draw a mask', see: 'Each orange bar moves to Mh: it stays or drops to zero. Each unit is kept with probability r = 0.5; a particular row need not keep half of its units. The blue originals stay fixed.', say: 'the mask is a coin for each unit, not a fixed quota.', enter(api) { enter(api, { phase: 1 }, { motion: 1 }, 1200); } },
      { title: 'Divide kept activations by r', see: 'The orange kept bars rise from 2 to 4 because 1/r = 2. The dropped bars stay at zero. The exact mean is 0.5 × 4 + 0.5 × 0 = 2; this says nothing about a later nonlinear output.', say: 'the mean masked activation equals the original activation when the activation is held fixed.', enter(api) { enter(api, { phase: 2 }, { motion: 1 }, 1400); } },
      { title: 'Average many fixed seeded masks', see: 'The teal ticks show the mean for each unit as the number of masks grows from 1 to 2000. They approach the blue bar heights with sampling error; they need not approach monotonically or land exactly on them. The orange bars show the most recent mask.', say: 'an expectation is a mean over masks, not the outcome of one mask.', enter(api) { enter(api, { phase: 3 }, { n: 2000 }, 3600); } },
      { title: 'Omit rescaling: the mean is wrong', see: 'Now the orange bars use Mh without division by r. The teal means settle near r × h = 1 while evaluation still uses the blue h = 2. Restore the rescaling switch to repair this mismatch.', say: 'without rescaling, the training mean is retention times the activation.', enter(api) { enter(api, { phase: 3, rescale: false }, { n: 2000 }, 3000); } },
      { title: 'A separate rule: observe one epoch', see: 'The blue point begins the lesson’s designed validation history, not a training run generated by the masks. Epoch 1 has loss 0.50 and initializes the yellow best checkpoint. Future checks are hidden; the policy uses strict decrease and patience 2.', say: 'the first finite validation check initializes the best checkpoint.', enter(api) { enter(api, { panel: 'patience' }); } },
      { title: 'A tie consumes patience', see: 'The blue history grows one epoch at a time: 0.50, 0.40, 0.40, 0.45. The exact tie counts as a bad check; the next worse check reaches patience 2 and the orange stop line appears at epoch 4. The yellow ring stays at epoch 2, and epoch 5 is never read.', say: 'a tie keeps the earlier checkpoint and increases the bad count.', enter(api) { enter(api, { panel: 'patience' }, { epoch: 5 }, 3600); } },
      { title: 'Restore the selected predictor', see: 'The yellow arrow returns to the selected predictor at epoch 2; the terminal trainer stopped at epoch 4. Try separate predeclared policies with the patience slider: patience 1 stops at 3, while patience 3 reaches 5 and selects 5. E[Mh/r | h] = h describes dropout; strict validation improvement defines checkpoint selection, and neither guarantees lower test loss.', say: 'restore the selected predictor for inference; keep its identity distinct from the terminal trainer state.', enter(api) { enter(api, { panel: 'patience', epoch: 5, restore: true }); } }
    ],
    controls: [
      { key: 'r', label: 'retention r', min: 0.25, max: 1, step: 0.05, change(api) { api.set({ panel: 'dropout', phase: 3 }); } },
      { key: 'n', label: 'number of fixed seeded masks', min: 1, max: 2000, step: 1, change(api) { api.set({ panel: 'dropout', phase: 3 }); } },
      { key: 'rescale', label: 'divide kept values by r', type: 'check', change(api) { api.set({ panel: 'dropout', phase: 3 }); } },
      { key: 'epoch', label: 'validation checks requested (capped at stop)', min: 1, max: 5, step: 1, change(api) { api.set({ panel: 'patience' }); } },
      { key: 'patience', label: 'patience P (a separate policy)', min: 1, max: 4, step: 1, change(api) { api.set({ panel: 'patience', epoch: 5, restore: true }); } }
    ],
    predict: [
      { q: 'For h = 2 and retention r = 0.5, what is the variance of Mh/r?', answer: 4, tol: 0.005, digits: 0, explain: 'The values are 0 and 4 with equal probability. E[H̃²] = 8, so Var(H̃) = 8 − 2² = 4.', reveal(api) { enter(api, { phase: 2, motion: 1 }); } },
      { q: 'For the designed losses 0.50, 0.40, 0.40, 0.45, 0.35, at which epoch does patience 2 stop?', answer: 4, tol: 0.01, digits: 0, explain: 'Epoch 2 improves; epochs 3 and 4 do not. Two consecutive bad checks stop at 4 and select epoch 2; the last value is not observed.', reveal(api) { enter(api, { panel: 'patience', epoch: 5, restore: true }); } }
    ]
  });
})();
