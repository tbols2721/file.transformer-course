/* Lesson 008: the lesson's slope triangle on y = 2x + 1. */
(function () {
  'use strict';
  const C = Viz.colors;
  const initial = { m: 2, b: 1, x1: 1, run: 3, legs: false, vertical: false, reference: '' };
  const reset = (api, values) => api.set(Object.assign({}, initial, values));
  const points = s => s.vertical ? [[2, 1], [2, 5]] :
    [[s.x1, s.m * s.x1 + s.b], [s.x1 + s.run, s.m * (s.x1 + s.run) + s.b]];
  const pair = p => '(' + Viz.fmt(p[0], 2) + ', ' + Viz.fmt(p[1], 2) + ')';
  function line(p, m, b, options) {
    let lo = -3, hi = 7;
    if (m !== 0) {
      const a = (-7 - b) / m, z = (15 - b) / m;
      lo = Math.max(lo, Math.min(a, z)); hi = Math.min(hi, Math.max(a, z));
    }
    p.line(lo, m * lo + b, hi, m * hi + b, options);
  }
  Viz.page({
    view: { xmin: -4, xmax: 10, ymin: -8, ymax: 16, equal: true },
    state: initial,
    draw(p, s) {
      const [a, z] = points(s), rise = z[1] - a[1];
      p.clear().grid({ step: 2 }).axes({ step: 2, xlabel: 'x', ylabel: 'y' });
      if (s.vertical) {
        p.line(2, -7, 2, 15, { color: C.blue, width: 3 });
        p.line(2, 1, 2, 5, { color: C.orange, width: 4 });
        p.text('x = 2', 2, 12, { color: C.blue, dx: 14 });
        p.text('run = 0', 2, 1, { color: C.teal, dx: 16, dy: 32 });
        p.text('rise = 4', 2, 3, { color: C.orange, dx: 16 });
        p.text('4 / 0 is undefined', -3, -5, { color: C.yellow });
      } else {
        if (s.reference) line(p, s.reference === 'm' ? 2 : 1, 1, { color: C.dim, dash: [5, 5], width: 1 });
        line(p, s.m, s.b, { color: C.blue, width: 3 });
        if (s.legs) {
          p.line(a[0], a[1], z[0], a[1], { color: C.teal, width: 3 });
          if (Math.abs(rise) > 1e-8) p.line(z[0], a[1], z[0], z[1], { color: C.orange, width: 3 });
          p.text('run', (a[0] + z[0]) / 2, a[1], { color: C.teal, align: 'center', dy: rise < 0 ? -22 : 24 });
          p.text(rise === 0 ? 'rise = 0' : 'rise', z[0], (a[1] + z[1]) / 2, { color: C.orange, dx: 16 });
        }
        p.dot(0, s.b, { color: C.yellow, r: 8, ring: true });
        p.text('b', 0, s.b, { color: C.yellow, dx: -18, dy: 10, align: 'right' });
        p.text('y = mx + b', 0, 14, { color: C.blue, align: 'right', dx: -40 });   // ends left of the axis numbers
        if (s.reference) p.text('grey: before', 0, 12, { color: C.dim, size: 12, align: 'right', dx: -40 });
      }
      p.dot(a[0], a[1], { color: C.blue, r: 5 }); p.dot(z[0], z[1], { color: C.blue, r: 5 });
      p.text('P', a[0], a[1], { color: C.blue, dx: -10, dy: -17, align: 'right' });
      p.text('Q', z[0], z[1], { color: C.blue, dx: 10, dy: rise < 0 ? 20 : -17 });
    },
    readouts: [
      { label: 'P = (x₁, y₁)', value: s => pair(points(s)[0]) },
      { label: 'Q = (x₂, y₂)', value: s => pair(points(s)[1]) },
      { label: 'run = x₂ − x₁', value: s => s.vertical ? 0 : s.run, digits: 2 },
      { label: 'rise = y₂ − y₁', value: s => s.vertical ? 4 : s.m * s.run, digits: 2 },
      { label: 'm = rise / run', value: s => s.vertical ? 'undefined (division by zero)' : MathX.secantSlope(x => s.m * x + s.b, s.x1, s.run), digits: 2 },
      { label: 'b = y at x = 0', value: s => s.vertical ? 'no y-intercept' : s.b, digits: 2 }
    ],
    steps: [
      { title: 'What stays the same along a line?', see: 'The blue line passes through the lesson’s points P = (1, 3) and Q = (4, 9). The yellow dot marks b, the height at x = 0. How can we measure its slope without trusting how steep it looks?',
        say: 'The slope measures the change in output for each unit of input.', enter(api) { reset(api); } },
      { title: 'Build the rise and run', see: 'The teal leg is the run, and the orange leg is the rise. For the lesson’s points, run = 4 − 1 = 3 and rise = 9 − 3 = 6, so m = 6/3 = 2. If x counts records and y measures seconds, the slope is seconds per record.',
        say: 'Six seconds divided by three records is two seconds per record.', enter(api) { reset(api, { legs: true }); } },
      { title: 'Slide the triangle', see: 'The blue line stays fixed while both endpoints slide left along it. The teal run and orange rise keep their lengths. Moving the triangle does not change its ratio.',
        say: 'On a straight line, the slope does not depend on where I measure it.',
        enter(api) { reset(api, { legs: true }); api.animate({ x1: 0 }, 1600, 'inOut'); } },
      { title: 'Enlarge the triangle', see: 'The left endpoint stays fixed while the other moves up the blue line. The teal run grows from 3 to 4, and the orange rise from 6 to 8. The ratio stays 2 because both changes grow by the same factor.',
        say: 'Eight divided by four is still two.',
        enter(api) { reset(api, { legs: true, x1: 0 }); api.animate({ run: 4 }, 1600, 'inOut'); } },
      { title: 'Change m, hold b fixed', see: 'The blue line turns as m falls from 2 to 1; the grey dashed line marks its starting position. The yellow y-intercept stays at b = 1. The teal run stays fixed while the orange rise shrinks.',
        say: 'Changing the slope turns the line about its y intercept.',
        enter(api) { reset(api, { legs: true, reference: 'm' }); api.animate({ m: 1 }, 1800, 'inOut'); } },
      { title: 'Change b, hold m fixed', see: 'The blue line rises as b changes from 1 to 3; the grey dashed line marks its starting position. The slope stays m = 1, so the two lines are parallel. Both endpoints rise together and the teal and orange legs keep their lengths.',
        say: 'Changing the intercept lifts the line without turning it.',
        enter(api) { reset(api, { m: 1, legs: true, reference: 'b' }); api.animate({ b: 3 }, 1800, 'inOut'); } },
      { title: 'The vertical exception', see: 'The blue vertical line contains the lesson’s points (2, 1) and (2, 5). The orange rise is 4, but the run is 0, so no teal leg has length. Division by zero is undefined: this line has no slope and is not a single-valued function of x.',
        say: 'A vertical line has zero run and no defined slope.', enter(api) { reset(api, { vertical: true, legs: true }); } },
      { title: 'Read y = mx + b', see: 'Return to the blue line y = 2x + 1 and its teal run and orange rise. For a nonvertical line, m = (y₂ − y₁)/(x₂ − x₁), and b is the yellow height at x = 0. Use the controls after answering the questions; a horizontal line has zero rise and slope zero.',
        say: 'Y equals m x plus b: m is the slope and b is the y intercept.', enter(api) { reset(api, { legs: true }); } }
    ],
    controls: [
      { key: 'm', label: 'slope m (nonvertical line)', min: -1, max: 2, step: 0.1 },
      { key: 'b', label: 'intercept b (nonvertical line)', min: -1, max: 3, step: 0.1 },
      { key: 'x1', label: 'slide: first input x₁', min: -1, max: 2, step: 0.1 },
      { key: 'run', label: 'size: run (nonvertical line)', min: 1, max: 4, step: 0.1 },
      { key: 'legs', label: 'show rise and run', type: 'check' },
      { key: 'vertical', label: 'vertical case: x = 2 (sliders apply after unchecking)', type: 'check' }
    ],
    predict: [
      { q: 'By hand: if m = −1 and the run is 3, what is the rise?', answer: -3, tol: 0.005, digits: 0,
        explain: 'Rise = m × run = (−1) × 3 = −3. A negative rise means the output falls.',
        reveal(api) { reset(api, { m: -1, legs: true }); } },
      { q: 'Keep m = 2, but lift b to 3. What is y at x = 4?', answer: 11, tol: 0.005, digits: 0,
        explain: 'y = mx + b = 2 × 4 + 3 = 11.',
        reveal(api) { reset(api, { legs: true }); api.animate({ b: 3 }, 1200, 'inOut'); } }
    ]
  });
})();
