/* Lesson 038: sufficient and largest windows for x^2 at 3, then |x|/x at 0. */
(function () {
  'use strict';
  const C = Viz.colors;
  const best = eps => eps / (Math.sqrt(9 + eps) + 3); // sqrt(9 + eps) - 3, without cancellation
  const proof = eps => Math.min(1, eps / 7);
  const delta = s => s.mode === 'jump' ? s.trial : s.rule === 'proof' ? proof(s.eps) : best(s.eps);
  const worst = s => s.mode === 'jump' ? 2 : 6 * delta(s) + delta(s) ** 2;
  const show = api => api.set({ band: true, window: true });

  Viz.page({
    view: { xmin: 1.6, xmax: 4.4, ymin: 0, ymax: 19 },
    state: { eps: 2, mode: 'square', rule: 'proof', trial: 0.5, band: false, window: false },
    draw(p, s) {
      const jump = s.mode === 'jump', a = jump ? 0 : 3, L = jump ? 1 : 9, d = delta(s);
      const left = jump ? -1.4 : 1.75, right = jump ? 1.4 : 4.25;
      const bottom = jump ? -1.4 : 0.8, top = jump ? Math.max(2.4, L + s.eps + 0.4) : 18;
      p.setView({ xmin: left - 0.15, xmax: right + 0.15, ymin: jump ? Math.min(-1.6, L - s.eps - 0.4) : 0, ymax: top + 0.6 });
      p.clear().grid({ step: jump ? 0.5 : 1 }).axes({ ticks: false, xlabel: 'x' });
      if (s.band) {
        p.rect(left, L - s.eps, right - left, 2 * s.eps, { fill: C.orange, fillAlpha: 0.12, width: 0 });
        for (const sign of [-1, 1]) p.line(left, L + sign * s.eps, right, L + sign * s.eps, { color: C.orange, dash: [5, 5], width: 1 });
        p.line(left, L, right, L, { color: C.yellow, dash: [3, 4], width: 1 });
        p.text('L = ' + L, right, L, { color: C.yellow, dy: -16, align: 'right' });
        p.text('L + ε', left, L + s.eps, { color: C.orange, dy: -14 });
        p.text('L − ε', left, L - s.eps, { color: C.orange, dy: 14 });
      }
      if (s.window) {
        p.rect(a - d, bottom, 2 * d, top - bottom, { fill: C.teal, fillAlpha: 0.10, width: 0 });
        for (const sign of [-1, 1]) p.line(a + sign * d, bottom, a + sign * d, top, { color: C.teal, dash: [4, 4], width: 1.5 });
        p.text(jump ? 'trial δ' : 'δ window', a, top, { color: C.teal, dy: -14, align: 'center' });
      }
      if (jump) {
        p.line(-1.3, -1, 0, -1, { color: C.blue, width: 2 });
        p.line(0, 1, 1.3, 1, { color: C.blue, width: 2 });
        if (s.window) {
          p.line(-d, -1, 0, -1, { color: C.blue, width: 5 });
          p.line(0, 1, d, 1, { color: C.blue, width: 5 });
          p.dot(-d / 2, -1, { color: C.red, r: 5 });
          p.text('x = −δ/2', -d / 2, -1, { color: C.red, dy: 23, align: 'center' });
        }
        for (const y of [-1, 1]) { p.dot(0, y, { color: C.bg, r: 6 }); p.dot(0, y, { color: C.blue, r: 6, ring: true }); }
      } else {
        p.fn(x => x * x, { from: 1.8, to: 4.2, color: C.blue, width: 2 });
        if (s.window) {
          p.fn(x => x * x, { from: a - d, to: a + d, color: C.blue, width: 5 });
          for (const x of [a - d, a + d]) { p.dot(x, x * x, { color: C.bg, r: 5 }); p.dot(x, x * x, { color: C.blue, r: 5, ring: true }); }
        }
        p.dot(a, L, { color: C.bg, r: 7 }); p.dot(a, L, { color: C.blue, r: 7, ring: true });
      }
      p.text(jump ? 's(x) = |x|/x, x ≠ 0' : 'f(x) = x²', left, top + 0.3, { color: C.blue, size: 13 });
      p.text('a = ' + a, a, bottom, { color: C.dim, dy: 14, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'ε (output tolerance)', value: s => s.band ? s.eps : 'add the band next', digits: 6 },
      { label: 'δ (drawn window half-width)', value: s => s.window ? delta(s) : 'add the window next', digits: 6 },
      { label: 'largest valid δ', value: s => !s.window ? 'add the window next' : s.mode === 'square' ? best(s.eps) : s.eps <= 2 ? 'none: no positive δ works' : 'any positive δ; no largest', digits: 6 },
      { label: 'sup |f(x) − L| on the window', value: s => s.window ? worst(s) : 'add the window next', digits: 6 },
      { label: 'test on all 0 < |x − a| < δ', value: s => !s.window ? 'window not shown yet' : s.mode === 'square' || s.eps > 2 ? 'every input passes' : 'fails at x = −δ/2' }
    ],
    steps: [
      { title: 'Can an input window answer any band?', see: 'The blue parabola is f(x) = x² near a = 3. The hollow circle at (3, 9) marks the input excluded from the limit test, although f(3) exists. Can we keep every nearby output as close to 9 as the challenger asks?',
        say: 'the limit tests nearby inputs and leaves out the input itself.',
        enter(api) { api.set({ eps: 2, mode: 'square', rule: 'proof', trial: 0.5, band: false, window: false }); } },
      { title: 'Set the output challenge', see: 'The orange band is centred on the yellow level L = 9 and has half-height ε = 2. Its dashed edges are at 7 and 11 and are excluded. The blue graph must stay strictly between them over the input window we choose next.',
        say: 'epsilon specifies the allowed error in the output.',
        enter(api) { api.set({ eps: 2, mode: 'square', rule: 'proof', trial: 0.5, band: true, window: false }); } },
      { title: 'Use the lesson’s reply', see: 'The teal strip uses δ = min(1, ε/7), the lesson’s sufficient reply. The thick blue graph over that strip stays inside the orange band; hollow endpoint markers exclude the window edges. The readout is the supremum of the error, its least upper bound: for this parabola the open window has no largest attained error.',
        say: 'a sufficient delta controls every input in the punctured window.',
        enter(api) { api.set({ eps: 2, mode: 'square', rule: 'proof', trial: 0.5, band: true, window: true }); } },
      { title: 'The largest window also works', see: 'The teal strip now uses the largest valid δ = √(9 + ε) − 3. Its right boundary meets the orange upper edge, but that input is excluded. The error supremum is ε; every interior error is strictly smaller, and any wider strip would admit a failure.',
        say: 'the largest working window can touch the band at its excluded boundary.',
        enter(api) { api.set({ eps: 2, mode: 'square', rule: 'largest', trial: 0.5, band: true, window: true }); } },
      { title: 'Halve the challenge again', see: 'The orange half-height moves from 2 through 1 and 0.5 to 0.25. The teal strip shrinks with it, while the blue function, a = 3 and L = 9 stay fixed. Each positive ε gets a positive δ; the formula, rather than a finite drawing, establishes that claim.',
        say: 'every positive output tolerance gets a positive input tolerance.',
        enter(api) { api.set({ eps: 2, mode: 'square', rule: 'largest', trial: 0.5, band: true, window: true }); api.animate({ eps: 1 }, 800, 'inOut').then(() => api.animate({ eps: 0.5 }, 800, 'inOut')).then(() => api.animate({ eps: 0.25 }, 800, 'inOut')); } },
      { title: 'A jump defeats every window', see: 'The blue graph is now s(x) = |x|/x near a = 0, with candidate L = 1 and ε = 1. As the teal trial window shrinks, the red point at x = −δ/2 stays inside it, but its output −1 remains outside the orange band. Its error is always 2, so no positive δ works; the two one-sided limits disagree.',
        say: 'shrinking the input window cannot remove a jump.',
        enter(api) { api.set({ eps: 1, mode: 'jump', rule: 'largest', trial: 0.5, band: true, window: true }); api.animate({ trial: 0.05 }, 2200, 'inOut'); } },
      { title: 'The quantifiers are the rule of the game', see: 'Return to the blue parabola, the orange band and the teal window. For every ε > 0, δ = √(9 + ε) − 3 > 0 ensures 0 < |x − 3| < δ implies |x² − 9| < ε. This is lim as x → 3 of x² = 9; the lesson’s smaller reply proves the same limit.',
        say: 'for every positive epsilon, choose delta before testing all the nearby inputs.',
        enter(api) { api.set({ eps: 0.5, mode: 'square', rule: 'largest', trial: 0.5, band: true, window: true }); } }
    ],
    controls: [
      { key: 'eps', label: 'challenger’s ε', min: 0.125, max: 7, step: 0.125, digits: 3, change: show },
      { key: 'mode', label: 'function and candidate limit', type: 'choice', options: [['square', 'x² at a = 3, L = 9'], ['jump', '|x|/x at a = 0, L = 1']], change: show },
      { key: 'rule', label: 'reply for x²', type: 'choice', options: [['proof', 'lesson: min(1, ε/7)'], ['largest', 'largest: √(9 + ε) − 3']], change: show },
      { key: 'trial', label: 'trial δ for the jump', min: 0.025, max: 1, step: 0.025, digits: 3, change: show }
    ],
    predict: [
      { q: 'For x² at a = 3 and ε = 1, what δ does the lesson’s rule min(1, ε/7) return?', answer: 1 / 7, tol: 0.000001, digits: 6,
        explain: 'min(1, 1/7) = 1/7, which rounds to 0.142857. The smaller input window satisfies both restrictions in the proof.',
        reveal(api) { api.set({ eps: 1, mode: 'square', rule: 'proof', trial: 0.5, band: true, window: true }); } },
      { q: 'For x² at a = 3 and ε = 7, what is the largest valid δ?', answer: 1, tol: 0.000001, digits: 6,
        explain: '√(9 + 7) − 3 = √16 − 3 = 1. At the excluded right endpoint, x = 4 gives error 16 − 9 = 7; interior errors are smaller.',
        reveal(api) { api.set({ eps: 7, mode: 'square', rule: 'largest', trial: 0.5, band: true, window: true }); } }
    ]
  });
})();
