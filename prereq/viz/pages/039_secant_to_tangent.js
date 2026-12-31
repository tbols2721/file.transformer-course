/* Lesson 039: the exact secant table for x^2 at 3, followed by a zoom and a corner. */
(function () {
  'use strict';
  const C = Viz.colors;
  const f = s => s.mode === 'square' ? x => x * x : Math.abs;
  const base = s => s.mode === 'square' ? 3 : 0;
  const increment = s => s.side === 'right' ? s.h : -s.h;
  const quotient = s => MathX.secantSlope(f(s), base(s), increment(s));
  const explore = api => api.set({ zoom: 1, secant: true, tangent: api.state.mode === 'square' });

  Viz.page({
    view: { xmin: 0.6, xmax: 5.4, ymin: -9, ymax: 27 },
    state: { h: 1, side: 'right', zoom: 1, mode: 'square', secant: false, tangent: false },
    draw(p, s) {
      const a = base(s), fun = f(s), y = fun(a), h = increment(s), q = quotient(s), corner = s.mode === 'corner';
      const rx = 2.4 / s.zoom, ry = (corner ? 3 : 18) / s.zoom, lo = a - 0.875 * rx, hi = a + 0.875 * rx;
      p.setView({ xmin: a - rx, xmax: a + rx, ymin: y - ry, ymax: y + ry });
      p.clear().grid({ step: Viz.niceStep(2 * rx, 8) }).axes({ ticks: false });
      if (corner) p.path([[lo, fun(lo)], [0, 0], [hi, fun(hi)]], { color: C.blue, width: 3.5 });
      else p.fn(fun, { from: lo, to: hi, color: C.blue, width: 3.5 });
      if (s.tangent && !corner) p.line(lo, y + 6 * (lo - a), hi, y + 6 * (hi - a), { color: C.yellow, width: 2.5, dash: [7, 5] });
      if (s.secant) {
        p.line(lo, y + q * (lo - a), hi, y + q * (hi - a), { color: C.teal, width: 1.5 });
        p.line(a, y, a + h, y, { color: C.dim, width: 1, dash: [3, 3] });
        p.line(a + h, y, a + h, fun(a + h), { color: C.dim, width: 1, dash: [3, 3] });
        p.dot(a + h, fun(a + h), { color: C.teal, r: 5 });
      }
      p.dot(a, y, { color: C.blue, r: 5 });
      p.text(corner ? 'P = (0, 0)' : 'P = (3, 9)', a, y, { color: C.blue, dx: corner ? -12 : 12, dy: 22, align: corner ? 'right' : 'left', size: 12 });
      p.text(corner ? 'f(x) = |x|' : 'f(x) = x²', a - 0.9 * rx, y + 0.88 * ry, { color: C.blue, size: 14 });
      if (s.secant) p.text('teal: secant through P and Q', a - 0.9 * rx, y + 0.88 * ry, { color: C.teal, dy: 23, size: 13 });
      if (s.tangent && !corner) p.text('yellow: y = 9 + 6(x − 3)', a - 0.9 * rx, y + 0.88 * ry, { color: C.yellow, dy: s.secant ? 46 : 23, size: 13 });
      if (s.secant) p.text('Q: moved point on the curve', a - 0.9 * rx, y - 0.86 * ry, { color: C.teal, size: 13 });
      p.text('x', a + 0.95 * rx, y - 0.96 * ry, { color: C.dim, align: 'right' });
      p.text('y', a - 0.95 * rx, y + 0.99 * ry, { color: C.dim, size: 12 });
    },
    readouts: [
      { label: 'h (nonzero input increment)', value: increment, digits: 5 },
      { label: '[f(a+h) − f(a)]/h', value: s => s.secant || s.tangent ? quotient(s) : 'add the secant next', digits: 5 },
      { label: 'f′(a)', value: s => s.mode === 'corner' ? 'does not exist' : s.tangent ? 6 : 'add the tangent later', digits: 5 },
      { label: 'quotient − f′(a)', value: s => s.mode === 'corner' ? 'no derivative to subtract' : s.tangent ? quotient(s) - 6 : 'add the tangent later', digits: 5 },
      { label: 'zoom (both axes, same factor)', value: s => s.zoom, digits: 1 },
      { label: 'visible x interval', value: s => '[' + Viz.fmt(base(s) - 2.4 / s.zoom, 3) + ', ' + Viz.fmt(base(s) + 2.4 / s.zoom, 3) + ']' }
    ],
    steps: [
      { title: 'What is the slope at one point?', see: 'The blue curve is f(x) = x² and the blue point P is fixed at (3, 9). What could a slope at this single point mean? A rise divided by a run needs a second point first.',
        say: 'the base point stays fixed while the other point moves.',
        enter(api) { api.set({ h: 1, side: 'right', zoom: 1, mode: 'square', secant: false, tangent: false }); } },
      { title: 'Join two points', see: 'The teal point Q is (4, 16), reached by h = 1, and the teal secant joins P to Q. Grey guides mark the input change and the output change. Its slope is (16 − 9)/1 = 7, an average rate over that interval.',
        say: 'the change in output divided by the change in input is seven.',
        enter(api) { api.set({ h: 1, side: 'right', zoom: 1, mode: 'square', secant: true, tangent: false }); } },
      { title: 'Read the positive rows in motion', see: 'The teal point moves toward the blue base point from the right while the curve stays fixed. At h = 1, 1/2, 1/4 and 1/8, its secant slopes are 7, 6.5, 6.25 and 6.125, the lesson’s table rows. Each halving reduces the slope’s excess over 6.',
        say: 'the secant slope is six plus h for every nonzero h.',
        enter(api) { api.set({ h: 1, side: 'right', zoom: 1, mode: 'square', secant: true, tangent: false }); api.animate({ h: 0.5 }, 800, 'inOut').then(() => api.animate({ h: 0.25 }, 800, 'inOut')).then(() => api.animate({ h: 0.125 }, 800, 'inOut')); } },
      { title: 'Name the limiting line', see: 'The dashed yellow line is the tangent with slope f′(3) = 6. The teal secant turns toward it as positive h shrinks further. No nonzero h gives exactly the tangent slope, and h = 0 is excluded from the quotient.',
        say: 'the derivative is the limit of the slopes, not division by zero.',
        enter(api) { api.set({ h: 0.125, side: 'right', zoom: 1, mode: 'square', secant: true, tangent: true }); api.animate({ h: 0.03125 }, 1800, 'inOut'); } },
      { title: 'Approach from the left too', see: 'Now the teal point approaches P from the left, while the yellow tangent stays fixed. At h = −1, −1/2, −1/4 and −1/8, the slopes are 5, 5.5, 5.75 and 5.875. They approach the same 6 from below; the input and output changes are both negative.',
        say: 'both sides approach the same finite slope, six.',
        enter(api) { api.set({ h: 1, side: 'left', zoom: 1, mode: 'square', secant: true, tangent: true }); api.animate({ h: 0.5 }, 800, 'inOut').then(() => api.animate({ h: 0.25 }, 800, 'inOut')).then(() => api.animate({ h: 0.125 }, 800, 'inOut')); } },
      { title: 'Move the view closer', see: 'The secant is hidden so the blue curve and dashed yellow tangent can be compared. The view zooms around P by the same factor on both axes. They become hard to separate near P because the vertical error is h², smaller than the linear scale |h| as h tends to zero.',
        say: 'near the base point, the tangent predicts the output change.',
        enter(api) { api.set({ h: 0.03125, side: 'right', zoom: 1, mode: 'square', secant: false, tangent: true }); api.animate({ zoom: 16 }, 2800, 'inOut'); } },
      { title: 'A corner has no common slope', see: 'The blue graph is now f(x) = |x| at P = (0, 0). The teal secant on the left has slope −1 for every negative h; switching the side gives slope 1 for every positive h. The secant lies on one straight arm of the graph, but the two sides never agree, so no tangent is drawn.',
        say: 'continuity alone does not give a derivative at a corner.',
        enter(api) { api.set({ h: 0.5, side: 'left', zoom: 1, mode: 'corner', secant: true, tangent: false }); } },
      { title: 'The derivative maps increments to changes', see: 'Return to the blue square function and zoom toward its yellow tangent at (3, 9). Here f(3+h) = 9 + 6h + h²: the derivative map is Df(3)[h] = 6h, and the remaining error divided by h is h → 0. The drawn tangent y = 9 + 6(x − 3) predicts output values; the linear map predicts output changes.',
        say: 'the derivative at three maps an input change h to the output change six times h.',
        enter(api) { api.set({ h: 0.03125, side: 'right', zoom: 1, mode: 'square', secant: false, tangent: true }); api.animate({ zoom: 16 }, 2800, 'inOut'); } }
    ],
    controls: [
      { key: 'h', label: 'size |h| (never zero)', min: 0.03125, max: 2, step: 0.03125, digits: 5, change: explore },
      { key: 'side', label: 'approach from', type: 'choice', options: [['right', 'right: h > 0'], ['left', 'left: h < 0']], change: explore },
      { key: 'mode', label: 'function', type: 'choice', options: [['square', 'x² at a = 3'], ['corner', '|x| at a = 0']], change: explore },
      { key: 'zoom', label: 'zoom around P (compare curve and tangent)', min: 1, max: 16, step: 0.25, digits: 2,
        change(api) { api.set({ secant: false, tangent: api.state.mode === 'square' }); } }
    ],
    predict: [
      { q: 'For f(x) = x² at a = 3, what is the secant slope when h = 1/2?', answer: 6.5, tol: 0.00001, digits: 5,
        explain: '[(7/2)² − 9]/(1/2) = (13/4)/(1/2) = 13/2 = 6.5. Equivalently, 6 + h = 6 + 1/2.',
        reveal(api) { api.set({ h: 0.5, side: 'right', zoom: 1, mode: 'square', secant: true, tangent: true }); } },
      { q: 'For the same function at a = 3, what is the secant slope when h = −1/2?', answer: 5.5, tol: 0.00001, digits: 5,
        explain: '[(5/2)² − 9]/(−1/2) = (−11/4)/(−1/2) = 11/2 = 5.5. Equivalently, 6 + h = 6 − 1/2.',
        reveal(api) { api.set({ h: 0.5, side: 'left', zoom: 1, mode: 'square', secant: true, tangent: true }); } }
    ]
  });
})();
