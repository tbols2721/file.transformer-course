/* Lesson 066: multiply samples by a conjugated pattern, then add tip to tail. */
(function () {
  'use strict';
  const C = Viz.colors;
  const samples = s => s.signal === 'integers' ? [1, 2, 3, 4] : MathX.linspace(0, 15, 16).map(n => Math.cos(2 * Math.PI * 3 * n / 16));
  const bin = s => Math.min(samples(s).length - 1, Math.round(s.k));
  const coefficient = s => MathX.dft(samples(s))[bin(s)];
  const signed = x => MathX.fmt(x, 3).replace('-', '−');
  const complex = z => signed(z[0]) + (z[1] < -0.0005 ? ' − ' : ' + ') + MathX.fmt(Math.abs(z[1]), 3) + 'i';
  function reset(api, values) { api.set(Object.assign({ signal: 'integers', k: 0, terms: 0, chain: false, bars: false, all: false }, values)); }
  Viz.page({
    view: { xmin: -4, xmax: 12, ymin: -8.5, ymax: 10.5, equal: true },
    state: { signal: 'integers', k: 0, terms: 0, chain: false, bars: false, all: false },
    draw(p, s) {
      const x = samples(s), N = x.length, k = bin(s), X = MathX.dft(x), count = s.terms * N;
      p.clear();
      p.text('Samples xₙ · n increases →', -2, 9.8, { color: C.blue, size: 13 });
      p.line(-2.4, 7, 10.7, 7, { color: C.dim, width: 1 });
      x.forEach((v, n) => { const at = -2 + 12 * n / (N - 1); p.line(at, 7, at, 7 + 0.5 * v, { color: C.blue, width: N > 8 ? 1 : 2 }); p.dot(at, 7 + 0.5 * v, { color: C.blue, r: N > 8 ? 2.5 : 3 }); });
      if (!s.chain) return;
      p.line(-3, 0, 10.8, 0, { color: C.dim, width: 1 }).line(0, -3, 0, 4.7, { color: C.dim, width: 1 });
      p.text('Re', 10.8, 0, { color: C.dim, dy: 15, align: 'right' }).text('Im', 0, 4.7, { color: C.dim, dx: 8 });
      p.text('Products xₙ e^(−2πikn/N)', -2, 5.7, { color: C.teal, size: 13 });
      let z = [0, 0];
      for (let n = 0; n < N; n++) {
        const t = MathX.clamp(count - n, 0, 1);
        if (t <= 0) break;
        const v = MathX.cx.mul([x[n], 0], MathX.cx.cis(-2 * Math.PI * k * n / N));
        const next = [z[0] + t * v[0], z[1] + t * v[1]];
        p.arrow(z[0], z[1], next[0], next[1], { color: C.teal, width: N > 8 ? 1.2 : 2, head: 8 }); z = next;
      }
      p.dot(z[0], z[1], { color: C.yellow, r: 4 });
      p.text(count >= N ? 'Xₖ' : 'partial sum', z[0], z[1], { color: C.yellow, dx: 8, dy: -14, size: 13 });
      if (s.bars) {
        p.text('|Xₖ| · bars filled through k = ' + (s.all ? N - 1 : k), -2, -4.1, { color: C.yellow, size: 13 });
        p.line(-2.4, -7.4, 10.7, -7.4, { color: C.dim, width: 1 });
        X.forEach((v, j) => {
          const at = -2 + 12 * j / N, w = 9 / N, h = MathX.cx.abs(v) * 0.27;
          if (j <= k || s.all) {
            if (h > 1e-10) p.rect(at, -7.4, w, h, { fill: C.yellow, color: C.yellow, fillAlpha: j === k ? 0.85 : 0.3, width: 1 });
            else p.line(at, -7.4, at + w, -7.4, { color: C.yellow, width: 3 });
          }
          if (j === k) p.text('k = ' + k, at + w / 2, -7.4, { color: C.yellow, align: 'center', dy: 19, size: 12 });
        });
      }
    },
    readouts: [
      { label: 'N; sample values xₙ', value: s => s.signal === 'integers' ? '4; (1, 2, 3, 4)' : '16; cos(2π × 3n/16)' },
      { label: 'test bin k', value: s => bin(s), digits: 0 },
      { label: 'Xₖ (complete sum)', value: s => s.chain && s.terms === 1 ? complex(coefficient(s)) : 'build the chain first' },
      { label: '|Xₖ| (complete sum)', value: s => s.chain && s.terms === 1 ? MathX.cx.abs(coefficient(s)) : 'build the chain first', digits: 3 }
    ],
    steps: [
      { title: 'Which rotating pattern matches?', see: 'The blue sticks are the lesson’s samples xₙ = (1, 2, 3, 4), in sample order. Which test pattern makes their products add up far from the origin? The sample strip uses half a drawing unit per sample unit; the complex plane below will use equal real and imaginary scales.',
        say: 'I will multiply each sample by a rotating unit number, then add the products.', enter(api) { reset(api, {}); } },
      { title: 'No rotation: build the sum', see: 'For k = 0 every unit factor is 1, so the teal product arrows point right. The yellow dot follows their sum and ends at X₀ = 10. The samples stay fixed while the arrows are added tip to tail.',
        say: 'Bin zero is the sum of the samples: ten.', enter(api) { reset(api, { chain: true }); api.animate({ terms: 1 }, 2400, 'inOut'); } },
      { title: 'Turn the factors clockwise', see: 'For k = 1 the factors are 1, −i, −1, i. The teal arrows now move right, down, left and up, ending at the yellow coefficient X₁ = −2 + 2i. Its modulus rounds to 2.828; partial cancellation makes it smaller than the sum of arrow lengths.',
        say: 'Bin one is minus two plus two i; the modulus is the distance from the origin.', enter(api) { reset(api, { k: 1, chain: true }); api.animate({ terms: 1 }, 2400, 'inOut'); } },
      { title: 'One bar per completed sum', see: 'The test bin steps through k = 0 … 3 while the samples stay fixed. Yellow bars record |Xₖ|, with height 0.27 drawing units per modulus unit; a yellow dash means zero. Bins 1 and 3 have equal moduli because their coefficients are conjugates.',
        say: 'The magnitude spectrum records the length of each completed sum.', enter(api) { reset(api, { chain: true, terms: 1, bars: true }); api.animate({ k: 3 }, 3200, 'inOut'); } },
      { title: 'A cosine can cancel', see: 'The blue samples now follow the lesson’s cosine with 3 cycles in N = 16 samples. Test bin k = 2 makes the teal chain return to the origin, so X₂ = 0 in exact arithmetic. A closed chain means cancellation, even though the samples are not all zero.',
        say: 'This cosine has no component in bin two.', enter(api) { reset(api, { signal: 'cosine', k: 2, chain: true }); api.animate({ terms: 1 }, 2600, 'inOut'); } },
      { title: 'A matching bin adds coherently', see: 'At k = 3 the same cosine produces a teal chain whose yellow endpoint is X₃ = 8 in exact arithmetic. Its arrows have a net rightward contribution; they need not all point in the same direction for a real cosine. Compare this endpoint with the closed chain in the preceding step.',
        say: 'A matching rotating pattern leaves a large sum after cancellation.', enter(api) { reset(api, { signal: 'cosine', k: 3, chain: true }); api.animate({ terms: 1 }, 2600, 'inOut'); } },
      { title: 'Scan the whole cosine spectrum', see: 'The test bin steps through k = 0 … 15 and fills the yellow bars. Only bins 3 and 13 have nonzero height in exact arithmetic, each with modulus 8. The chain changes with k; the blue samples stay fixed.',
        say: 'A real cosine uses a pair of rotating patterns with opposite directions.', enter(api) { reset(api, { signal: 'cosine', chain: true, terms: 1, bars: true }); api.animate({ k: 15 }, 4000, 'inOut'); } },
      { title: 'A coefficient is a sum, not an amplitude', see: 'The full yellow spectrum remains while the teal chain shows bin k = 13. The rule is Xₖ = Σₙ xₙ e^(−2πikn/N); each pattern’s multiplier is Xₖ/N. For this cosine the paired coefficients are 8, so the real cosine amplitude is 2 × 8/16 = 1.',
        say: 'I divide each Fourier coefficient by the sample count to get its basis multiplier.', enter(api) { reset(api, { signal: 'cosine', k: 13, chain: true, terms: 1, bars: true, all: true }); } }
    ],
    controls: [
      { key: 'k', label: 'test bin k (four-sample input stops at 3)', min: 0, max: 15, step: 1, change(api) { api.set({ k: bin(api.state), chain: true, terms: 1, bars: true, all: true }); } },
      { key: 'signal', label: 'lesson signal', type: 'choice', options: [['integers', '(1, 2, 3, 4)'], ['cosine', '3 cycles in 16 samples']], change(api) { api.set({ k: bin(api.state), chain: true, terms: 1, bars: true, all: true }); } }
    ],
    predict: [
      { q: 'For x = (1, 2, 3, 4), what is X₀?', answer: 10, tol: 0.005, digits: 0,
        explain: 'At k = 0 all factors are 1, so X₀ = 1 + 2 + 3 + 4 = 10.', reveal(api) { api.goto(1); } },
      { q: 'For x = (1, 2, 3, 4), what is the real part of X₁?', answer: -2, tol: 0.005, digits: 0,
        explain: 'The products are 1, −2i, −3, 4i. Their real parts add to 1 − 3 = −2.', reveal(api) { api.goto(2); } }
    ]
  });
})();
