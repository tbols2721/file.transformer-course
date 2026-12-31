/* Lesson 014: reverse the coordinates of the lesson's (3, 8). */
(function () {
  'use strict';
  const C = Viz.colors;
  const initial = { b: 2, x: 3, mirror: false, logarithm: false, swap: 0, marks: false };
  const reset = (api, values) => api.set(Object.assign({}, initial, values));
  const pair = (x, y) => '(' + Viz.fmt(x, 3) + ', ' + Viz.fmt(y, 3) + ')';
  function curve(b) {
    let lo = -3, hi = 9;
    if (b > 1) hi = Math.min(hi, Math.log(9) / Math.log(b));
    if (b < 1) lo = Math.max(lo, Math.log(9) / Math.log(b));
    return MathX.linspace(lo, hi, 300).map(x => [x, b ** x]);
  }
  Viz.page({
    view: { xmin: -3.5, xmax: 9.5, ymin: -3.5, ymax: 9.5, equal: true },
    state: initial,
    draw(p, s) {
      const y = s.b ** s.x, pts = curve(s.b);
      p.clear().grid({ step: 1 }).axes({ step: 2, xlabel: 'x', ylabel: 'y' });
      if (s.mirror) {
        p.line(-3, -3, 9, 9, { color: C.dim, dash: [4, 4], width: 1 });
        p.text('y = x', 6, 6, { color: C.dim, dx: -12, dy: -18, align: 'right' });
      }
      p.path(pts, { color: C.blue, width: 3 });
      p.text('y = bˣ', -3, 9, { color: C.blue });
      if (s.logarithm && s.b !== 1) {
        p.path(pts.map(v => [v[1], v[0]]), { color: C.orange, width: 3 });
        p.text('y = log_b x', -3, 8.2, { color: C.orange });
      }
      if (s.mirror && s.b === 1) {
        p.line(1, -3, 1, 9, { color: C.dim, dash: [2, 5], width: 2 });
        p.text('x = 1: no inverse function', -3, 8.2, { color: C.dim, size: 12 });
      }
      if (s.marks) {
        for (let k = 0; k <= 3; k++) {
          p.dot(k, s.b ** k, { color: C.yellow, r: 3 });
          if (k < 3) p.arrow(k, -0.7, k + 1, -0.7, { color: C.yellow, width: 1.5, head: 6 });
        }
        p.text('step 1 → factor b', 1.5, -0.7, { color: C.yellow, align: 'center', dy: 20, size: 12 });
      }
      if (s.mirror) {
        const qx = MathX.lerp(s.x, y, s.swap), qy = MathX.lerp(y, s.x, s.swap);
        p.line(s.x, y, y, s.x, { color: C.dim, width: 1, dash: [3, 4] });
        p.dot(qx, qy, { color: C.orange, r: 5 });
        p.text('Q', qx, qy, { color: C.orange, dx: 12, dy: 17 });
      }
      p.dot(s.x, y, { color: C.teal, r: 5 });
      p.text('P', s.x, y, { color: C.teal, align: 'right', dx: -12, dy: -16 });
    },
    readouts: [
      { label: 'base b', value: s => s.b, digits: 3 },
      { label: 'P = (x, bˣ)', value: s => pair(s.x, s.b ** s.x) },
      { label: 'reflected point (bˣ, x)', value: s => pair(s.b ** s.x, s.x) },
      { label: 'log_b(bˣ)', value: s => s.b === 1 ? 'undefined: base one has no logarithm' : Math.log(s.b ** s.x) / Math.log(s.b), digits: 3 },
      { label: 'step of 1: bˣ⁺¹ / bˣ', value: s => s.b ** (s.x + 1) / s.b ** s.x, digits: 3 },
      { label: 'outputs at x = 0, 1, 2, 3', value: s => [0, 1, 2, 3].map(x => Viz.fmt(s.b ** x, 3)).join(', ') }
    ],
    steps: [
      { title: 'What does it mean to undo an exponential?', see: 'The blue curve is y = bˣ, starting with b = 2. The teal point P is the lesson’s (3, 8): the exponent 3 produces the value 8. How would a picture show the rule that takes the value back to the exponent?',
        say: 'Two to the power three is eight.', enter(api) { reset(api); } },
      { title: 'Swap the coordinates', see: 'The grey dashed diagonal is y = x, our mirror. The orange point Q moves from the teal point P to its reflection, from (3, 8) to (8, 3), along the thin grey guide. Swapping coordinates reverses the roles of input and output; both axes use the same scale.',
        say: 'Three comma eight reflects to eight comma three.',
        enter(api) { reset(api, { mirror: true }); api.animate({ swap: 1 }, 1600, 'inOut'); } },
      { title: 'Every point has its reflected partner', see: 'The orange curve is y = log_b x, the reflection of the blue exponential. The teal point slides while the orange point follows its reflection, ending at the lesson’s pair (−2, 1/4) and (1/4, −2). The logarithm accepts only positive inputs, because exponential outputs are positive.',
        say: 'Log base two of one quarter is minus two.',
        enter(api) { reset(api, { mirror: true, logarithm: true, swap: 1 }); api.animate({ x: -2 }, 2600, 'inOut'); } },
      { title: 'Equal input steps multiply the output', see: 'The yellow arrows mark input steps of 1, and yellow dots mark the corresponding points on the blue curve. With b = 2, the outputs at x = 0, 1, 2, 3 are 1, 2, 4, 8: each step multiplies by 2. The teal point moves along this curve while its orange partner reads the exponent back.',
        say: 'Adding one to the exponent multiplies the output by the base.',
        enter(api) { reset(api, { x: 0, mirror: true, logarithm: true, swap: 1, marks: true }); api.animate({ x: 3 }, 2400, 'inOut'); } },
      { title: 'A base below one gives decay', see: 'The base changes while the teal point keeps its exponent fixed and the orange point stays reflected. At b = 0.5, the yellow dots at x = 0, 1, 2, 3 have heights 1, 0.5, 0.25, 0.125. Each input step still multiplies by the base, so the outputs now halve.',
        say: 'With base one half, adding one to the exponent halves the output.',
        enter(api) { reset(api, { mirror: true, logarithm: true, swap: 1, marks: true }); api.animate({ b: 0.5 }, 2000, 'inOut'); } },
      { title: 'Why base one has no logarithm', see: 'At b = 1 the blue curve is the horizontal line y = 1. Its grey dotted reflection is x = 1, with many outputs for the same input. The orange point lies on that relation, but there is no orange logarithm curve: the inverse would not be a function.',
        say: 'One to every real power is one, so the output cannot identify the exponent.',
        enter(api) { reset(api, { b: 1, mirror: true, logarithm: true, swap: 1 }); } },
      { title: 'One fact, read in either direction', see: 'The blue and orange curves return to the lesson’s base and points. For b > 0 and b ≠ 1, log_b(bˣ) = x for every real x; for y > 0, b^(log_b y) = y. Use the exponent and base sliders after answering the questions; at b = 1 the readout states why the logarithm is undefined.',
        say: 'The logarithm gives back the exponent that produced a positive value.',
        enter(api) { reset(api, { mirror: true, logarithm: true, swap: 1 }); } }
    ],
    controls: [
      { key: 'x', label: 'exponent x of the teal point', min: -2, max: 3, step: 0.05 },
      { key: 'b', label: 'base b (1 has no logarithm)', min: 0.5, max: 2, step: 0.05 }
    ],
    predict: [
      { q: 'By hand: what is log base 2 of 0.5?', answer: -1, tol: 0.005, digits: 0,
        explain: '2⁻¹ = 1/2 = 0.5, so log base 2 of 0.5 is −1.',
        reveal(api) { reset(api, { mirror: true, logarithm: true, swap: 1 }); api.animate({ x: -1 }, 1400, 'inOut'); } },
      { q: 'With base b = 0.5, what is bˣ at x = −2?', answer: 4, tol: 0.005, digits: 0,
        explain: '(1/2)⁻² = 1/(1/2)² = 1/(1/4) = 4. Its reflected point is (4, −2).',
        reveal(api) { reset(api, { b: 0.5, x: 0, mirror: true, logarithm: true, swap: 1 }); api.animate({ x: -2 }, 1400, 'inOut'); } }
    ]
  });
})();
