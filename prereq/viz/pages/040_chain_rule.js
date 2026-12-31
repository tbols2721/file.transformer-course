/* Lesson 040: u(x) = 3x² − 1, f(v) = v². The lesson calls the input increment h. */
(function () {
  'use strict';
  const C = Viz.colors;
  const u = (x, mode) => mode === 'flat' ? (x < 0 ? x * x : 0) : 3 * x * x - 1;
  const du = (x, mode) => mode === 'flat' ? (x < 0 ? 2 * x : 0) : 6 * x;
  const f = v => v * v;
  function numbers(s) {
    const a = u(s.c, s.mode), delta = u(s.c + s.h, s.mode) - a;
    return { a, delta, inner: du(s.c, s.mode), outer: 2 * a,
      ratio: MathX.secantSlope(x => f(u(x, s.mode)), s.c, s.h) };
  }
  const reset = (api, values) => api.set(Object.assign({ c: 1, h: 0.1, mode: 'quadratic', rows: 3, approx: false, reveal: 1 }, values));
  Viz.page({
    view: { xmin: 0, xmax: 10, ymin: -0.7, ymax: 6.4 },
    state: { c: 1, h: 0.1, mode: 'quadratic', rows: 1, approx: false, reveal: 1 },
    draw(p, s) {
      p.clear();
      const d = numbers(s), zoom = Math.sqrt(0.1 / s.h);
      const rows = [
        { y: 5, base: s.c, change: s.h, k: 40, color: C.blue, name: 'x', tag: 'h', guess: s.h },
        { y: 2.7, base: d.a, change: d.delta, k: 5, color: C.teal, name: 'u(x)', tag: 'Δu', guess: d.inner * s.h },
        { y: 0.4, base: f(d.a), change: d.ratio * s.h, k: 1, color: C.orange, name: 'y = f(u(x))', tag: 'Δy', guess: d.outer * d.inner * s.h }
      ];
      rows.slice(0, s.rows).forEach((r, i) => {
        const alpha = i === s.rows - 1 ? s.reveal : 1, end = 2 + r.change * r.k * zoom;
        p.line(0.5, r.y, 9.5, r.y, { color: C.dim, width: 1, alpha });
        p.line(2, r.y, end, r.y, { color: r.color, width: 6, alpha });
        p.line(2, r.y - 0.12, 2, r.y + 0.12, { color: r.color, alpha });
        p.line(end, r.y - 0.12, end, r.y + 0.12, { color: r.color, alpha });
        if (r.change === 0) p.dot(2, r.y, { color: r.color, ring: true, r: 6, alpha });
        p.text(r.name + ': ' + Viz.fmt(r.base, 6) + ' → ' + Viz.fmt(r.base + r.change, 6), 0.5, r.y + 0.5, { color: r.color, size: 13, alpha, dy: -4 });
        p.text(r.tag + ' = ' + Viz.fmt(r.change, 6), 9.5, r.y, { color: r.color, size: 13, align: 'right', dy: 25, alpha });
        if (s.approx && i > 0) {
          const e = 2 + r.guess * r.k * zoom;
          p.line(2, r.y - 0.45, e, r.y - 0.45, { color: C.pink, width: 3, dash: [5, 3] });
          if (r.guess === 0) p.dot(2, r.y - 0.45, { color: C.pink, ring: true, r: 4 });
        }
      });
      if (s.rows > 1) p.text('u′(c) = ' + Viz.fmt(d.inner, 3), 6.7, 3.9, { color: C.teal, size: 13 });
      if (s.rows > 2) p.text('f′(u(c)) = ' + Viz.fmt(d.outer, 3), 6.7, 1.6, { color: C.orange, size: 13 });
    },
    readouts: [
      { label: 'u′(c)', value: s => numbers(s).inner, digits: 6 },
      { label: 'f′(u(c))', value: s => numbers(s).outer, digits: 6 },
      { label: 'f′(u(c)) × u′(c)', value: s => { const d = numbers(s); return d.inner * d.outer; }, digits: 6 },
      { label: 'measured Δy/h', value: s => numbers(s).ratio, digits: 6 },
      { label: 'Δu/h', value: s => numbers(s).delta / s.h, digits: 6 },
      { label: 'Δy/Δu', value: s => { const d = numbers(s); return d.delta === 0 ? 'undefined: Δu = 0' : Viz.fmt(d.ratio * s.h / d.delta, 6); } }
    ],
    steps: [
      { title: 'What happens to a small input step?', see: 'The blue interval starts at c = 1 and has length h on the x line. What happens when u(x) = 3x² − 1 and then f(v) = v² carry it forward? Each row has its own scale; the drawing zooms as h shrinks, so use the printed lengths.',
        say: 'I send a small input change through the inner function and then the outer function.',
        enter(api) { reset(api, { rows: 1 }); } },
      { title: 'The inner function stretches it', see: 'The teal interval appears on the u line while c and h stay fixed. Its endpoints are the inner function applied to the blue endpoints. The finite factor Δu/h approaches u′(c) as h shrinks.',
        say: 'The inner rate tells me the change in u per unit change in x.',
        enter(api) { reset(api, { rows: 2, reveal: 0 }); api.animate({ reveal: 1 }, 900, 'inOut'); } },
      { title: 'The outer function stretches it again', see: 'The orange interval appears on the y line after squaring the teal endpoints. At c = 1 the inner rate is 6 and the outer rate is 4, evaluated at u(c) = 2. These local rates predict a total rate of 24; a finite interval can have a different ratio.',
        say: 'Six units of inner change per input unit, times four output units per inner unit, gives twenty four.',
        enter(api) { reset(api, { reveal: 0 }); api.animate({ reveal: 1 }, 900, 'inOut'); } },
      { title: 'Compare true changes with local predictions', see: 'The pink dashed segments below the teal and orange intervals predict u′(c)h and f′(u(c))u′(c)h. They use the derivatives at the fixed starting point. With a finite h the curved functions leave a gap between prediction and measurement.',
        say: 'Multiplying local rates predicts a small change, not an exact finite change.',
        enter(api) { reset(api, { approx: true }); } },
      { title: 'Shrink to the lesson’s interval', see: 'The intervals shrink until h = 0.01 while c stays at 1. The finite factors finish at 6.030000 and 4.060300, with product 24.483609. The pink prediction and orange measurement draw closer as the interval narrows.',
        say: 'As the input interval shrinks, the measured rate approaches the product of the local rates.',
        enter(api) { reset(api, { approx: true }); api.animate({ h: 0.01 }, 2600, 'inOut'); } },
      { title: 'A zero inner change breaks cancellation', see: 'Switch to the lesson’s u(x) = x² for x < 0 and u(x) = 0 for x ≥ 0, with c = 0. The blue step points right, but the teal and orange intervals collapse to rings: their changes are zero. Δy/Δu is undefined, while Δy/h and the derivative product are both 0; the proof must never divide by Δu.',
        say: 'A zero inner change breaks the cancellation argument, but it does not break the chain rule.',
        enter(api) { reset(api, { mode: 'flat', c: 0, approx: true }); } },
      { title: 'The local rates multiply', see: 'Return to the quadratic inner function and shrink h again at c = 1. The teal and orange rates stay fixed while the measured ratio approaches their product. For differentiable inner and outer functions, (f∘u)′(c) = f′(u(c))u′(c).',
        say: 'The derivative of f after u is the derivative of f at u of c, times the derivative of u at c.',
        enter(api) { reset(api, { h: 0.01, approx: true }); api.animate({ h: 0.001 }, 2400, 'inOut'); } }
    ],
    controls: [
      { key: 'h', label: 'input length h (the sketch’s dx)', min: 0.001, max: 0.1, step: 0.001, digits: 3 },
      { key: 'mode', label: 'inner function (resets c and h)', type: 'choice', options: [['quadratic', 'u(x) = 3x² − 1; c = 1'], ['flat', 'zero inner increment; c = 0']],
        change(api) { reset(api, { mode: api.state.mode, c: api.state.mode === 'flat' ? 0 : 1, approx: true }); } },
      { key: 'approx', label: 'pink derivative predictions', type: 'check' }
    ],
    predict: [
      { q: 'Use u(x) = 3x² − 1 and f(v) = v². At c = 1, h = 0.05, what change in y does the derivative product predict?', answer: 1.2, tol: 0.005, digits: 6,
        explain: 'u(1) = 2, u′(1) = 6, f′(2) = 4. The prediction is 4 × 6 × 0.05 = 1.2.',
        reveal(api) { reset(api, { h: 0.05, approx: true }); } },
      { q: 'For the same quadratic inner function, c = 1 and h = 0.02, what is the finite inner factor Δu/h?', answer: 6.06, tol: 0.005, digits: 6,
        explain: 'Δu = 6h + 3h², so Δu/h = 6 + 3h = 6 + 3 × 0.02 = 6.06.',
        reveal(api) { reset(api, { h: 0.02, approx: true }); } }
    ]
  });
})();
