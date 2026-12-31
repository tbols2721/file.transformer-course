/* Lesson 044 calls the accumulation G. Its Gaussian example uses midpoint sums with 2000 pieces. */
(function () {
  'use strict';
  const C = Viz.colors;
  const rate = (t, kind) => kind === 'linear' ? t : kind === 'step' ? (t < 0.5 ? 0 : 1) : Math.exp(-t * t);
  const G = (x, kind) => kind === 'linear' ? x * x / 2 : kind === 'step' ? Math.max(0, x - 0.5) : MathX.riemann(t => rate(t, kind), 0, x, 2000, 'mid');
  const slope = s => MathX.secantSlope(x => G(x, s.kind), s.x, s.h);
  const reset = (api, values) => api.set(Object.assign({ kind: 'gaussian', x: 0.7, h: 0.4, area: false, graph: false, strip: false, tangent: false, left: false }, values));
  function region(p, a, b, kind, color, alpha) {
    // The step's corner is included exactly, so a polygon never bridges the jump diagonally.
    const pts = kind === 'step' ? [[a, rate(a, kind)], ...(a < 0.5 && b >= 0.5 ? [[0.5, 0], [0.5, 1]] : []), [b, rate(b, kind)]]
      : MathX.linspace(a, b, 80).map(t => [t, rate(t, kind)]);
    p.path([[a, 0], ...pts, [b, 0]], { close: true, fill: color, fillAlpha: alpha, width: 0 });
  }
  Viz.page({
    view: { xmin: -0.2, xmax: 1.7, ymin: -0.3, ymax: 4.5 },
    state: { kind: 'gaussian', x: 0.7, h: 0.4, area: false, graph: false, strip: false, tangent: false, left: false },
    draw(p, s) {
      const lo = Math.min(0, s.x - 0.2), hi = Math.max(s.kind === 'linear' ? 3.5 : 1.4, s.x + s.h + 0.1);
      const top = s.kind === 'linear' ? 6 : 3;
      const ymax = s.kind === 'linear' ? 15 : Math.max(4.5, top + G(hi, s.kind) + 0.8), ymin = s.kind === 'linear' ? -1.5 : -0.35;
      const gx = G(s.x, s.kind), fx = rate(s.x, s.kind), q = slope(s);
      p.setView({ xmin: lo - 0.2, xmax: hi + 0.2, ymin, ymax }); p.clear();
      [0, ...(s.graph ? [top] : [])].forEach(y => {
        p.line(lo, y, hi, y, { color: C.dim, width: 1 });
        p.line(0, y - 0.08, 0, y + 0.08, { color: C.dim, width: 1 });
      });
      if (s.area && s.x !== 0) region(p, Math.min(0, s.x), Math.max(0, s.x), s.kind, C.teal, 0.25);
      if (s.strip) {
        region(p, s.x, s.x + s.h, s.kind, C.orange, 0.40);
        p.line(s.x, 0, s.x, top + gx, { color: C.dim, width: 1, dash: [3, 5] });
        p.line(s.x + s.h, 0, s.x + s.h, top + G(s.x + s.h, s.kind), { color: C.dim, width: 1, dash: [3, 5] });
        p.line(s.x, q, s.x + s.h, q, { color: C.orange, width: 2, dash: [4, 3] });
        p.line(s.x, 0, s.x + s.h, 0, { color: C.orange, width: 4 });
      }
      if (s.kind === 'step') {
        p.line(lo, 0, 0.5, 0, { color: C.blue, width: 3 }); p.line(0.5, 1, hi, 1, { color: C.blue, width: 3 });
        p.dot(0.5, 0, { color: C.blue, ring: true, r: 4 }); p.dot(0.5, 1, { color: C.blue, r: 4 });
      } else p.path(MathX.linspace(lo, hi, 140).map(t => [t, rate(t, s.kind)]), { color: C.blue, width: 3 });
      if (s.graph) {
        const xs = MathX.linspace(lo, hi, 140);
        if (s.kind === 'step') xs.push(0.5);
        xs.sort((a, b) => a - b);
        p.path(xs.map(t => [t, top + G(t, s.kind)]), { color: C.yellow, width: 3 });
        // Extend the short secant so its angle remains visible as the strip narrows.
        const a = s.x - 0.15, b = s.x + Math.max(0.25, s.h);
        if (s.tangent && !(s.kind === 'step' && s.x === 0.5)) p.line(a, top + gx + fx * (a - s.x), b, top + gx + fx * (b - s.x), { color: C.pink, width: 3, dash: [3, 4] });
        if (s.strip) {
          p.line(a, top + gx + q * (a - s.x), b, top + gx + q * (b - s.x), { color: C.orange, width: 2 });
          p.dot(s.x + s.h, top + G(s.x + s.h, s.kind), { color: C.orange, ring: true, r: 5 });
        }
        if (s.left) p.line(s.x - s.h, top + G(s.x - s.h, s.kind), s.x, top + gx, { color: C.teal, width: 4 });
        p.dot(s.x, top + gx, { color: C.yellow, r: 4 });
        p.text('G(x) = ∫₀ˣ f(t) dt', lo, ymax - 0.06 * (ymax - ymin), { color: C.yellow, size: 14, dy: -4 });
        p.text('G = 0', hi, top, { color: C.dim, size: 12, align: 'right', dy: 18 });
      }
      p.dot(s.x, fx, { color: C.blue, r: 4 });
      const label = s.kind === 'linear' ? 'f(t) = t' : s.kind === 'step' ? 'f(t): 0 before 1/2, then 1' : 'f(t) = exp(−t²)';
      p.text(label, lo, s.kind === 'linear' ? 4.8 : 1.35, { color: C.blue, size: 14, dy: -4 });
      p.text('a = 0', 0, 0, { color: C.dim, size: 12, dy: 20, align: 'right', dx: -6 });
      p.text('x = ' + Viz.fmt(s.x, 3), hi, s.kind === 'linear' ? 4.8 : 1.35, { color: C.yellow, size: 12, dy: -4, align: 'right' });
      if (s.strip) p.text('h = ' + Viz.fmt(s.h, 3), s.x + s.h, 0, { color: C.orange, size: 12, dy: 40, align: 'right' });
    },
    readouts: [
      { label: 'x', value: s => s.x, digits: 6 },
      { label: 'f(x)', value: s => rate(s.x, s.kind), digits: 6 },
      { label: 'G(x) (Gaussian: midpoint estimate)', value: s => G(s.x, s.kind), digits: 6 },
      { label: '[G(x + h) − G(x)]/h', value: slope, digits: 6 },
      { label: 'strip G(x + h) − G(x)', value: s => G(s.x + s.h, s.kind) - G(s.x, s.kind), digits: 6 },
      { label: 'rectangle f(x)h', value: s => rate(s.x, s.kind) * s.h, digits: 6 },
      { label: 'G′(x)', value: s => s.kind === 'step' && s.x === 0.5 ? 'does not exist at the jump' : Viz.fmt(rate(s.x, s.kind), 6) },
      { label: 'left quotient', value: s => s.left ? Viz.fmt(MathX.secantSlope(x => G(x, s.kind), s.x, -s.h), 6) : 'shown in jump example' }
    ],
    steps: [
      { title: 'How does an area acquire a slope?', see: 'The blue curve is the lesson’s rate f(t) = exp(−t²). The fixed lower limit is a = 0 and the marked endpoint is x = 0.7. If this endpoint moves, how fast does the area accumulated from a change?',
        say: 'I want the rate of change of the accumulated area.',
        enter(api) { reset(api, {}); } },
      { title: 'Sweep out the accumulated area', see: 'The endpoint moves right from 0 to 0.7, leaving the teal region behind. Its signed area is G(x), the lesson’s name for the accumulation function. Here f is positive, so the accumulated area grows.',
        say: 'The accumulation is the integral from the fixed start to the moving endpoint.',
        enter(api) { reset(api, { x: 0, area: true }); api.animate({ x: 0.7 }, 2400, 'inOut'); } },
      { title: 'Draw the total as a second curve', see: 'The yellow curve above is G, and its marked point follows the moving endpoint. The blue rate below and the yellow total above share the horizontal scale, with separate zero lines and the same vertical unit. At the end G(0.7) rounds to 0.600686.',
        say: 'The height of the upper curve is the accumulated area under the lower curve.',
        enter(api) { reset(api, { x: 0, area: true, graph: true }); api.animate({ x: 0.7 }, 2400, 'inOut'); } },
      { title: 'A strip below is a secant rise above', see: 'The orange strip opens to width h = 0.4 at the fixed x = 0.7. Its area is the rise between the endpoints of the orange secant of G above; dividing by h gives the dashed orange average height below. The secant is extended past its endpoints so its direction stays visible.',
        say: 'The secant slope of the accumulation is the average height of the rate over the strip.',
        enter(api) { reset(api, { h: 0.001, area: true, graph: true, strip: true }); api.animate({ h: 0.4 }, 1500, 'inOut'); } },
      { title: 'Shrink the strip toward a tangent', see: 'The pink dashed tangent has slope f(x), while the orange secant uses the strip’s average height. Shrink h from 0.4 to 0.001 with x fixed at 0.7. The final quotient and rate round to 0.612198 and 0.612626; the strip area approaches f(x)h in relative error.',
        say: 'For a continuous rate, shrinking the strip makes its average height approach the height at the endpoint.',
        enter(api) { reset(api, { area: true, graph: true, strip: true, tangent: true }); api.animate({ h: 0.001 }, 3000, 'inOut'); } },
      { title: 'Negative, zero, then positive rate', see: 'Switch to the lesson’s triangle example f(t) = t, extended to negative inputs, and move x from −1 to 3. The yellow G(x) = x²/2 falls where the blue rate is negative, has a level pink tangent at zero, then rises where the rate is positive. The final values are f(3) = 3 and G(3) = 4.5.',
        say: 'The sign of the rate tells me whether the accumulation falls, stays level at a point, or rises.',
        enter(api) { reset(api, { kind: 'linear', x: -1, h: 0.1, area: true, graph: true, strip: true, tangent: true }); api.animate({ x: 3 }, 3600, 'inOut'); } },
      { title: 'At a jump, there may be no tangent', see: 'Use the lesson’s rate that jumps from 0 to 1 at x = 1/2. At the yellow corner the orange right secant has slope 1, while the teal left secant has slope 0. Their limits disagree, so G′(1/2) does not exist: continuity of the rate matters.',
        say: 'A jump in the rate can give a corner in the accumulated total.',
        enter(api) { reset(api, { kind: 'step', x: 0.5, h: 0.1, area: true, graph: true, strip: true, left: true }); } },
      { title: 'The fundamental theorem', see: 'Return to the Gaussian rate at the fixed x = 0.7 and narrow the orange strip again. The orange secant approaches the pink tangent of the yellow accumulation curve. Where f is continuous, G′(x) = f(x): the slope of the total is the height of the rate.',
        say: 'The derivative of the integral from a to x of f is f of x, where f is continuous.',
        enter(api) { reset(api, { area: true, graph: true, strip: true, tangent: true }); api.animate({ h: 0.001 }, 2400, 'inOut'); } }
    ],
    controls: [
      { key: 'x', label: 'moving endpoint x', min: -1, max: 3, step: 0.05, digits: 2 },
      { key: 'h', label: 'strip width h', min: 0.001, max: 0.4, step: 0.001, digits: 3 },
      { key: 'kind', label: 'rate (resets endpoint and strip)', type: 'choice', options: [['gaussian', 'exp(−t²): lesson’s strip'], ['linear', 't: lesson’s triangle'], ['step', 'jump at 1/2: lesson’s corner']],
        change(api) { const kind = api.state.kind; reset(api, { kind, x: kind === 'linear' ? 3 : kind === 'step' ? 0.5 : 0.7, h: 0.1, area: true, graph: true, strip: true, tangent: true, left: kind === 'step' }); } }
    ],
    predict: [
      { q: 'Use f(t) = t and G(x) = x²/2. At x = 3 and h = 0.2, what is the secant slope [G(x+h) − G(x)]/h?', answer: 3.1, tol: 0.005, digits: 6,
        explain: 'The quotient is ((x+h)² − x²)/(2h) = x + h/2. Thus 3 + 0.2/2 = 3.1.',
        reveal(api) { reset(api, { kind: 'linear', x: 3, h: 0.2, area: true, graph: true, strip: true, tangent: true }); } },
      { q: 'For the same f(t) = t, what is G′(−0.5)? Keep the sign of the rate.', answer: -0.5, tol: 0.005, digits: 6,
        explain: 'G(x) = x²/2, so G′(x) = x. At x = −0.5 the derivative is −0.5: the accumulated total is falling.',
        reveal(api) { reset(api, { kind: 'linear', x: -0.5, h: 0.1, area: true, graph: true, strip: true, tangent: true }); } }
    ]
  });
})();
