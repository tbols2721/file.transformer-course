/* Lesson 037: a threshold controls every term of the tail, including the threshold term. */
(function () {
  'use strict';
  const C = Viz.colors;
  const term = (s, n) => s.mode === 'reciprocal' ? 1 / n : (-1) ** n;
  const threshold = s => s.mode === 'reciprocal' ? Math.floor(1 / s.eps) + 1 : s.eps > 1 ? 1 : null;
  const show = api => api.set({ band: true, mark: true });

  Viz.page({
    view: { xmin: -2, xmax: 45, ymin: -1.6, ymax: 1.6 },
    state: { eps: 0.25, mode: 'reciprocal', band: false, mark: false },
    draw(p, s) {
      const N = threshold(s);
      p.clear().axes({ ticks: false, xlabel: 'n', ylabel: s.mode === 'reciprocal' ? 'aₙ' : 'bₙ' });
      for (const n of [10, 20, 40]) {
        p.line(n, -1.3, n, 1.12, { color: C.grid, width: 1 });
        p.text(String(n), n, -1.42, { color: C.dim, align: 'center', size: 12 });
      }
      if (s.band) {
        p.rect(0.5, -s.eps, 40.5, 2 * s.eps, { fill: C.teal, fillAlpha: 0.13, width: 0 });
        for (const sign of [-1, 1]) p.line(0.5, sign * s.eps, 41, sign * s.eps, { color: C.teal, dash: [5, 5], width: 1 });
        p.line(0.5, 0, 41, 0, { color: C.yellow, width: 1.5 });
        p.text('L = 0', 41, 0, { color: C.yellow, dx: 5, dy: 18, size: 12, align: 'right' });
        p.text('L + ε', 40, s.eps, { color: C.teal, dy: -15, align: 'right' });
        p.text('L − ε', 40, -s.eps, { color: C.teal, dy: 16, align: 'right' });
      }
      for (let n = 1; n <= 40; n++) {
        const y = term(s, n), outside = s.band && Math.abs(y) >= s.eps;
        p.dot(n, y, { color: outside ? C.orange : C.blue, r: 3.5, ring: outside });
      }
      if (s.mark && N !== null) {
        p.line(N, -1.25, N, 1.18, { color: C.yellow, dash: [3, 5], width: 1.5 });
        p.dot(N, term(s, N), { color: C.yellow, r: 7, ring: true });
        p.text('N = ' + N, N, 1.18, { color: C.yellow, dy: -14, align: 'center' });
      }
      p.text(s.mode === 'reciprocal' ? 'aₙ = 1/n' : 'bₙ = (−1)ⁿ', 24, 1.42, { color: C.blue, align: 'center' });
      if (s.mark && N === null) p.text('No N works for this band', 22, -1.23, { color: C.orange, align: 'center' });
    },
    readouts: [
      { label: 'ε (open band half-width)', value: s => s.band ? s.eps : 'add the band next', digits: 3 },
      { label: 'N (smallest valid threshold)', value: s => !s.mark ? 'mark the threshold next' : threshold(s) === null ? 'no N works' : String(threshold(s)) },
      { label: '|a_N − L| (or |b_N − L|)', value: s => !s.mark ? 'mark the threshold next' : threshold(s) === null ? 'no threshold term' : Math.abs(term(s, threshold(s))), digits: 6 },
      { label: 'visible indices', value: () => '1 … 40; the sequence continues' }
    ],
    steps: [
      { title: 'Can every late term stay close?', see: 'The blue dots are the sequence aₙ = 1/n, with index n along the horizontal axis and term aₙ as height. The picture stops at n = 40; the sequence continues. Can every sufficiently late term stay within any requested distance of zero?',
        say: 'one over n is the height of the dot at index n.',
        enter(api) { api.set({ eps: 0.25, mode: 'reciprocal', band: false, mark: false }); } },
      { title: 'The challenger chooses a band', see: 'The teal band has half-width ε = 0.25 around the yellow level L = 0. Its dashed edges are excluded: blue dots pass the strict test, while orange rings fail it. The term at n = 4 sits on the upper edge and fails.',
        say: 'within epsilon means strictly less than epsilon away.',
        enter(api) { api.set({ eps: 0.25, mode: 'reciprocal', band: true, mark: false }); } },
      { title: 'Reply with a threshold', see: 'The yellow vertical line marks N = 5, and the yellow ring picks out its term. Every blue dot at or after that line lies inside the teal band. The reason continues beyond the picture: n ≥ N implies 1/n ≤ 1/N < ε.',
        say: 'from index five onward, every term is inside this band.',
        enter(api) { api.set({ eps: 0.25, mode: 'reciprocal', band: true, mark: true }); } },
      { title: 'A narrower band needs a later threshold', see: 'The teal half-width shrinks from 0.25 to 0.10 while the blue sequence stays fixed. The yellow threshold moves from N = 5 to N = 11. At the end, n = 10 is on the excluded edge, so it cannot be the threshold.',
        say: 'a smaller tolerance can require a later threshold.',
        enter(api) { api.set({ eps: 0.25, mode: 'reciprocal', band: true, mark: true }); api.animate({ eps: 0.1 }, 2400, 'inOut'); } },
      { title: 'A failure that never goes away', see: 'Now bₙ = (−1)ⁿ alternates between −1 and 1, with L = 0 and ε = 1. Every orange ring sits on an excluded edge, so no N works. In fact no candidate limit works: the recurring values are distance 2 apart, so an open band of half-width 1 cannot contain both.',
        say: 'bounded terms need not converge; the failures never stop.',
        enter(api) { api.set({ eps: 1, mode: 'alternate', band: true, mark: true }); } },
      { title: 'The rule answers every positive tolerance', see: 'Return to the blue sequence 1/n and shrink the teal half-width from 0.10 to 0.05; the yellow threshold moves from 11 to 21. For every ε > 0, N = floor(1/ε) + 1 gives |aₙ − 0| ≤ 1/N < ε for all n ≥ N. That argument proves aₙ → 0; finitely many drawn dots cannot prove it.',
        say: 'for every positive epsilon, there is a threshold that works for every later index.',
        enter(api) { api.set({ eps: 0.1, mode: 'reciprocal', band: true, mark: true }); api.animate({ eps: 0.05 }, 2400, 'inOut'); } }
    ],
    controls: [
      { key: 'eps', label: 'tolerance ε', min: 0.05, max: 1.25, step: 0.05, digits: 3, change: show },
      { key: 'mode', label: 'sequence (candidate L = 0)', type: 'choice', options: [['reciprocal', 'aₙ = 1/n'], ['alternate', 'bₙ = (−1)ⁿ']], change: show }
    ],
    predict: [
      { q: 'Before moving the slider: for aₙ = 1/n and ε = 0.20, what is the smallest valid N?', answer: 6, tol: 0.01, digits: 0,
        explain: '1/n < 0.20 means n > 5. The smallest integer reply is N = 6, and every later reciprocal is smaller.',
        reveal(api) { api.set({ eps: 0.2, mode: 'reciprocal', band: true, mark: true }); } },
      { q: 'For bₙ = (−1)ⁿ and candidate L = 0, what is |b₁₀₀ − L|?', answer: 1, tol: 0.001, digits: 0,
        explain: 'The even index gives (−1)¹⁰⁰ = 1, so |1 − 0| = 1. This is outside the open band with ε = 1.',
        reveal(api) { api.set({ eps: 1, mode: 'alternate', band: true, mark: true }); } }
    ]
  });
})();
