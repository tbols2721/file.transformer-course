/* Lesson 072: the four-outcome hand example, in bits throughout. */
(function () {
  'use strict';
  const C = Viz.colors, P = [0.5, 0.25, 0.125, 0.125], Q = [0.125, 0.5, 0.125, 0.25];
  const base = { stage: 1, amount: 0, swap: false, kind: 'four', b: 0.5, rise: 1 };
  function laws(s) {
    let p = s.kind === 'coin' ? [s.b, 1 - s.b] : P.slice();
    let q = s.kind === 'coin' ? p.slice() : s.kind === 'missing' ? [1, 0, 0, 0] :
      s.kind === 'uniform' ? [0.25, 0.25, 0.25, 0.25] : P.map((v, i) => MathX.lerp(v, Q[i], s.amount));
    return s.swap ? [q, p] : [p, q];
  }
  const entropy = p => p.reduce((a, v) => a + (v ? -v * Math.log2(v) : 0), 0);
  const cross = (p, q) => p.reduce((a, v, i) => a + (v === 0 ? 0 : q[i] === 0 ? Infinity : -v * Math.log2(q[i])), 0);
  function values(s) { const [p, q] = laws(s), h = entropy(p), ce = cross(p, q); return { p, q, h, ce, kl: ce - h }; }
  const show = v => Number.isFinite(v) ? Viz.fmt(v, 3) : '+∞';
  const vector = a => '(' + a.map(show).join(', ') + ')';
  const full = api => api.set({ stage: 4, rise: 1 });
  Viz.page({
    view: { xmin: -0.65, xmax: 9.25, ymin: -0.55, ymax: 3.8 },
    state: { ...base },
    draw(p, s) {
      const d = values(s), n = d.p.length, coin = s.kind === 'coin', compare = s.stage >= 4 && !coin;
      p.clear();
      p.line(0, 0, 3.8, 0, { color: C.dim, width: 1 }).line(0, 0, 0, 3, { color: C.dim, width: 1 });
      p.text('Probabilities', 1.9, 3.55, { align: 'center', color: C.dim });
      p.text('1', 0, 3, { dx: -10, align: 'right', color: C.dim });
      p.text('0', 0, 0, { dx: -10, align: 'right', color: C.dim });
      d.p.forEach((v, i) => {
        const x = 0.25 + i * 3.5 / n;
        p.rect(x, 0, 0.3, 3 * v, { color: C.teal, fill: C.teal, fillAlpha: 0.6, width: 1 });
        if (compare) p.rect(x + 0.34, 0, 0.3, 3 * d.q[i], { color: C.orange, fill: C.orange, fillAlpha: 0.6, width: 1 });
      });
      p.text(coin ? 'heads → tails' : 'outcomes 1 → 4', 1.9, 0, { dy: 24, align: 'center', color: C.dim });
      if (s.stage < 2 && !coin) return;
      p.line(5, 0, 8.7, 0, { color: C.dim, width: 1 });
      p.text(coin ? 'Coin entropy (0 to 1 bit)' : 'Surprise (0 to 3 bits)', 6.85, 3.55, { align: 'center', color: C.dim });
      if (coin) {
        p.fn(x => 3 * entropy([(x - 5) / 3.5, 1 - (x - 5) / 3.5]), { from: 5, to: 8.5, color: C.blue, width: 3 });
        p.line(6.75, 0, 6.75, 3, { color: C.dim, width: 1, dash: [3, 4] });
        p.dot(5 + 3.5 * s.b, 3 * d.h, { color: C.yellow, r: 6 });
        p.text('b: 0 → 1', 6.75, 0, { dy: 24, align: 'center', color: C.dim });
        return;
      }
      [d.p, ...(compare ? [d.q] : [])].forEach((law, j) => law.forEach((v, i) => {
        const x = 5.25 + i * 3.5 / n + 0.34 * j, color = j ? C.orange : C.teal;
        if (v > 0) p.rect(x, 0, 0.3, -Math.log2(v) * s.rise, { color, fill: color, fillAlpha: 0.32, width: 1 });
        else p.arrow(x + 0.15, 2.5, x + 0.15, 3.2, { color, width: 2 });
      }));
      if (s.stage >= 3) {
        p.line(5, d.h, 8.7, d.h, { color: C.yellow, width: 2 });
        p.text(!Number.isFinite(d.ce) ? 'H(p,q) = D(p∥q) = +∞' : compare ? 'solid H(p); dashed H(p,q)' : 'solid H(p)', 6.85, 0, { dy: 24, align: 'center', color: C.yellow, size: 12 });
      }
      if (compare && Number.isFinite(d.ce) && d.kl > 0.001) {
        p.line(5, d.ce, 8.7, d.ce, { color: C.yellow, width: 2, dash: [5, 4] });
        p.line(8.9, d.h, 8.9, d.ce, { color: C.yellow, width: 4 });
      }
    },
    readouts: [
      { label: 'p (teal)', value: s => vector(laws(s)[0]) },
      { label: 'q (orange)', value: s => vector(laws(s)[1]) },
      { label: '−log₂ pᵢ, bits', value: s => vector(laws(s)[0].map(v => v ? -Math.log2(v) : Infinity)) },
      { label: 'pᵢ × (−log₂ pᵢ), bits', value: s => vector(laws(s)[0].map(v => v ? -v * Math.log2(v) : 0)) },
      { label: 'H(p), bits', value: s => values(s).h, digits: 3 },
      { label: 'H(p,q), bits', value: s => show(values(s).ce) },
      { label: 'D(p∥q), bits', value: s => show(values(s).kl) },
      { label: 'D(q∥p), bits', value: s => { const [p, q] = laws(s); return show(cross(q, p) - entropy(q)); } }
    ],
    steps: [
      { title: 'Which average measures surprise?', see: 'The teal bars are p = (1/2, 1/4, 1/8, 1/8), in outcome order. Their heights use the probability scale from 0 to 1. How can these weights turn separate surprises into one average?',
        say: 'Entropy weights each surprise by how often that outcome happens.', enter(api) { api.set({ ...base }); } },
      { title: 'Give each outcome its surprise', see: 'The teal bars on the right rise to the surprises 1, 2, 3 and 3 bits. This panel uses its own scale from 0 to 3 bits; the left probabilities stay fixed. Halving a positive probability adds one bit of surprise.',
        say: 'Surprise in bits is minus log base two of the probability.', enter(api) { api.set({ ...base, stage: 2, rise: 0 }); api.animate({ rise: 1 }, 1100, 'inOut'); } },
      { title: 'Weight, then add', see: 'The yellow line marks H(p) = 1.750 bits, the p-weighted average of the teal surprises. The terms are 1/2, 1/2, 3/8 and 3/8 bits. The height is an average, not the unweighted mean of the bars.',
        say: 'Entropy is one point seven five zero bits.', enter(api) { api.set({ ...base, stage: 3 }); } },
      { title: 'Change the belief, keep the world', see: 'Orange bars show q moving from p to (1/8, 1/2, 1/8, 1/4), and its surprises on the right. The dashed yellow average still uses p as weights: at the endpoint H(p,q) = 2.375 bits and the yellow gap is 0.625 bits. Along this straight path away from p the gap grows.',
        say: 'Cross entropy is entropy plus the K L divergence of p from q.', enter(api) { api.set({ ...base, stage: 4 }); api.animate({ amount: 1 }, 2600, 'inOut'); } },
      { title: 'Swap the two roles', see: 'The teal weights now use the former q, and the orange prediction uses the former p. The yellow gap is now 0.500 bits instead of 0.625 bits. Swapping changes which surprises carry the large weights.',
        say: 'K L divergence depends on the direction.', enter(api) { api.set({ ...base, stage: 4, amount: 1, swap: true }); } },
      { title: 'A zero prediction can break finiteness', see: 'The orange belief is q = (1, 0, 0, 0), while every teal probability is positive. The orange arrows mean unbounded surprise, not a bar of finite height. H(p,q) and D(p∥q) are infinite; reversing the roles gives D(q∥p) = 1.000 bit.',
        say: 'A positive world probability and a zero prediction give infinite expected loss.', enter(api) { api.set({ ...base, stage: 4, kind: 'missing' }); } },
      { title: 'A whole coin distribution on one curve', see: 'The left bars now describe the coin p = (b, 1 − b). The blue curve is its entropy in bits against b, with horizontal range 0 to 1 and vertical range 0 to 1 bit. The yellow point moves from b = 0.9 to the maximum at b = 1/2, H(p) = 1.000 bit; the endpoint entropies at b = 0 and b = 1 are zero.',
        say: 'A fair coin has the largest entropy of any coin.', enter(api) { api.set({ ...base, stage: 4, kind: 'coin', b: 0.9 }); api.animate({ b: 0.5 }, 2200, 'inOut'); } },
      { title: 'The gap has a name', see: 'Return to the four-outcome example: teal is p and orange is q. The yellow levels obey H(p,q) = H(p) + D(p∥q), with D(p∥q) ≥ 0 and equality exactly when p = q. Move the mixture slider back to zero to make the two levels meet.',
        say: 'The smallest cross entropy is the entropy, reached when the belief equals the world.', enter(api) { api.set({ ...base, stage: 4, amount: 1 }); } }
    ],
    controls: [
      { key: 'amount', label: 'mixture from p to the lesson q', min: 0, max: 1, step: 0.01, change(api) { api.set({ kind: 'four', swap: false }); full(api); } },
      { key: 'swap', label: 'swap p and q', type: 'check', change: full },
      { key: 'kind', label: 'example', type: 'choice', options: [['four', 'four outcomes'], ['uniform', 'uniform belief'], ['missing', 'missing prediction support'], ['coin', 'coin entropy']], change(api) { api.set({ swap: false }); full(api); } },
      { key: 'b', label: 'coin: probability b of heads', min: 0, max: 1, step: 0.01, change(api) { api.set({ kind: 'coin', swap: false }); full(api); } }
    ],
    predict: [
      { q: 'Keep p = (1/2, 1/4, 1/8, 1/8), but let every q entry be 1/4. What is D(p∥q), in bits?', answer: 0.25, tol: 0.0005, digits: 3,
        explain: 'Each q surprise is 2 bits, so H(p,q) = 2. Subtract H(p) = 1.75: 2 − 1.75 = 0.25 bit.', reveal(api) { api.set({ ...base, stage: 4, kind: 'uniform' }); } },
      { q: 'Before moving the coin control: what is H(p) in bits for p = (1/2, 1/2)?', answer: 1, tol: 0.0005, digits: 3,
        explain: 'Each surprise is 1 bit. The weighted sum is (1/2) × 1 + (1/2) × 1 = 1 bit.', reveal(api) { api.set({ ...base, stage: 4, kind: 'coin', b: 0.5 }); } }
    ]
  });
})();
