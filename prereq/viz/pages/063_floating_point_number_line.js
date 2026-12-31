/* Lesson 063: normal binary ticks, nearest rounding, and the gap at a power of two. */
(function () {
  'use strict';
  const C = Viz.colors;
  const defaults = { bits: 3, x: 1.3125, detail: false, rounding: false, motion: 0 };
  function ticks(s) {
    const n = 2 ** (Math.round(s.bits) - 1), out = [0];
    for (let e = -2; e <= 3; e++) for (let k = 0; k < n; k++) out.push((1 + k / n) * 2 ** e);
    return out;
  }
  function rounding(s) {
    const values = ticks(s), x = s.x;
    let i = values.findIndex(v => v > x);
    if (i < 0) i = values.length - 1;
    const a = values[i - 1], b = values[i], gap = b - a, mid = (a + b) / 2;
    // The lower index within this interval has an even last bit exactly when a/gap is even.
    const fl = x < mid ? a : x > mid ? b : (Math.round(a / gap) % 2 === 0 ? a : b);
    return { a, b, gap, fl, error: fl - x };
  }
  const enter = (api, values, target) => { api.set(Object.assign({}, defaults, values)); if (target) api.animate(target, 1800, 'inOut'); };
  const explore = api => api.set({ detail: true, rounding: true, motion: 1 });
  Viz.page({
    view: { xmin: -0.8, xmax: 16.8, ymin: -2.7, ymax: 2.4 },
    state: Object.assign({}, defaults),
    draw(p, s) {
      const values = ticks(s), d = rounding(s), y = 1;
      p.clear();
      p.text('Normal ticks (e = −2 … 3), plus zero', 0, 1.8, { color: C.blue, size: 13 });
      p.line(0, y, 16, y, { color: C.dim, width: 1 });
      values.forEach(v => p.line(v, y - 0.12, v, y + 0.12, { color: C.blue, width: values.length > 60 ? 0.7 : 1.5 }));
      [1, 2, 4, 8].forEach(v => p.text(String(v), v, y, { color: C.dim, align: 'center', dy: 28, size: 12 }));
      if (!s.detail) return;
      p.line(d.a, y + 0.28, d.b, y + 0.28, { color: C.yellow, width: 3 });
      // A separate affine enlargement makes even the narrowest gap visible on a small screen.
      const local = z => 2 + 11 * (z - d.a) / d.gap, ly = -1.4;
      p.text('Local gap, enlarged horizontally', 0, -0.1, { color: C.dim, size: 12 });
      p.line(2, ly, 13, ly, { color: C.yellow, width: 2 });
      [d.a, d.b].forEach(v => {
        p.line(local(v), ly - 0.15, local(v), ly + 0.15, { color: C.blue });
        p.text(Viz.fmt(v, 6), local(v), ly, { color: C.blue, align: 'center', dy: 29, size: 12 });
      });
      p.line(7.5, ly - 0.1, 7.5, ly + 0.35, { color: C.dim, dash: [3, 4], width: 1 });
      if (s.rounding) {
        p.dot(local(s.x), ly + 0.55, { color: C.teal, r: 5 });
        p.line(local(s.x), ly + 0.55, local(s.x), ly, { color: C.teal, dash: [3, 4], width: 1 });
        p.dot(local(MathX.lerp(s.x, d.fl, s.motion)), ly, { color: C.orange, r: 6 });
      }
    },
    readouts: [
      { label: 'significand bits p (fraction bits p − 1)', value: s => Math.round(s.bits), digits: 0 },
      { label: 'x', value: s => s.x, digits: 6 },
      { label: 'nearest tick fl(x)', value: s => rounding(s).fl, digits: 6 },
      { label: 'local gap b − a', value: s => rounding(s).gap, digits: 6 },
      { label: 'half the local gap', value: s => rounding(s).gap / 2, digits: 6 },
      { label: 'signed error fl(x) − x', value: s => rounding(s).error, digits: 6 },
      { label: '|error| / half gap', value: s => Math.abs(rounding(s).error) * 2 / rounding(s).gap, digits: 6 },
      { label: 'Python binary64: spacing above 1.0', value: () => (2 ** -52).toExponential(15) }
    ],
    steps: [
      { title: 'Why do the ticks spread out?', see: 'The blue ticks are all positive normal values of this toy binary format, plus zero. It starts with the lesson’s 2 fraction bits: p = 3 including the leading bit, with exponents extended from −2 through 3. Why does each interval between powers of two contain the same count of ticks?',
        say: 'a fixed number of significands must fill a wider interval as the exponent grows.', enter(api) { enter(api, {}); } },
      { title: 'Enlarge one gap', see: 'The yellow segment marks one gap; the lower line enlarges that gap horizontally. With p = 3, the gap is 0.250000 between 1 and 2, 0.500000 between 2 and 4, and 1.000000 between 4 and 8. The grey mark is halfway between the blue endpoints.',
        say: 'each increase of the exponent doubles the gap.', enter(api) { enter(api, { detail: true }); } },
      { title: 'Round to the nearer tick', see: 'The teal dot is x; the orange dot moves to its nearest tick. For x = 1.312500, the rounded value is 1.250000 and the signed error is −0.062500. Its magnitude is at most the half-gap, 0.125000; an exact midpoint uses the even last bit.',
        say: 'rounding to nearest moves a number by at most half the gap between its neighbours.',
        enter(api) { enter(api, { detail: true, rounding: true }, { motion: 1 }); } },
      { title: 'Cross a power of two', see: 'The guided move takes teal x from 1.875000 to 2.375000 while p stays at 3. The yellow gap doubles from 0.250000 to 0.500000 as x crosses 2. The enlarged lower line keeps a fixed width, so read its endpoint numbers to see the change.',
        say: 'the gap depends on the magnitude, and doubles above a power of two.',
        enter(api) { enter(api, { detail: true, rounding: true, motion: 1, x: 1.875 }, { x: 2.375 }); } },
      { title: 'More bits make the gap smaller', see: 'The guided change raises p from 3 to 5 while x stays at 2.375000. The local gap falls from 0.500000 to 0.125000, and this x becomes a tick. The orange dot then sits directly below the teal dot: the error is zero.',
        say: 'more fraction bits add ticks without changing the exponent range.',
        enter(api) { enter(api, { detail: true, rounding: true, motion: 1, x: 2.375 }, { bits: 5 }); } },
      { title: 'One tenth is not a binary tick', see: 'This toy omits subnormals: teal x = 0.100000 is below its smallest positive tick, 0.250000, and rounds to orange zero. That range limit is separate from the binary fact: 1/10 has denominator 2 × 5, so no finite binary significand stores it exactly. Extending the exponent range cannot remove the factor 5.',
        say: 'one tenth has an endless binary expansion, whatever finite precision I choose.',
        enter(api) { enter(api, { detail: true, rounding: true, x: 0.1 }, { motion: 1 }); } },
      { title: 'The same rule for Python’s float', see: 'The blue ticks still show the toy; Python’s binary64 float uses p = 53 significant bits, including 52 fraction bits. Its spacing above 1.0 is ε = 2⁻⁵² = 2.220446049250313e−16. In the normal finite range, nearest rounding gives fl(x) = x(1 + δ), with |δ| ≤ u = 2⁻⁵³; the absolute error is bounded by half the local gap.',
        say: 'epsilon is the gap above one; unit roundoff is half epsilon and bounds relative rounding error in the normal finite range.',
        enter(api) { enter(api, { detail: true, rounding: true, motion: 1 }); } }
    ],
    controls: [
      { key: 'bits', label: 'significand bits p, including the leading bit', min: 2, max: 5, step: 1, change: explore },
      { key: 'x', label: 'real input x (normal ticks start at 0.25)', min: 0, max: 12, step: 0.0005, digits: 6, change: explore }
    ],
    predict: [
      { q: 'With p = 3, what is the gap between ticks in [4, 8)?', answer: 1, tol: 0.0005, digits: 6,
        explain: 'There are 2² = 4 ticks in a binade. Its width is 8 − 4 = 4, so the gap is 4/4 = 1.',
        reveal(api) { enter(api, { x: 4.5, detail: true }); } },
      { q: 'With p = 3, what does the midpoint x = 1.375 round to? Use ties to an even last bit.', answer: 1.5, tol: 0.0005, digits: 6,
        explain: 'The neighbours are 1.25 = 1 + 1/4 and 1.5 = 1 + 2/4. Each distance is 0.125; fraction index 2 is even, so choose 1.5.',
        reveal(api) { enter(api, { x: 1.375, detail: true, rounding: true }, { motion: 1 }); } }
    ]
  });
})();
