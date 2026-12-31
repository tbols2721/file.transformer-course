/* Lesson 013: preserve area while splitting bx into two strips. */
(function () {
  'use strict';
  const C = Viz.colors;
  const initial = { x: 2, b: 6, mode: 'square', move: 0, corner: 0 };
  const reset = (api, values) => api.set(Object.assign({}, initial, values));
  // Lift clear of the square, rotate rigidly, then lower onto its top edge.
  function movingStrip(x, h, t) {
    const lift = MathX.clamp(t * 3, 0, 1), turn = MathX.clamp(t * 3 - 1, 0, 1), land = MathX.clamp(t * 3 - 2, 0, 1);
    const ox = MathX.lerp(x + h, x, land), oy = MathX.lerp((x + h + 0.5) * lift, x, land);
    const rotation = MathX.mat2.rotation(turn * Math.PI / 2);
    return [[0, 0], [h, 0], [h, x], [0, x]].map(v => { const w = MathX.mat2.apply(rotation, v); return [ox + w[0], oy + w[1]]; });
  }
  Viz.page({
    view: { xmin: -2, xmax: 12, ymin: -3, ymax: 14, equal: true },
    state: initial,
    draw(p, s) {
      const x = s.x, h = s.b / 2, split = !['square', 'whole'].includes(s.mode);
      p.clear();
      p.text('Positive lengths: x > 0, b > 0', -1, 13, { color: C.dim, size: 13 });
      p.rect(0, 0, x, x, { color: C.blue, fill: C.blue, fillAlpha: 0.25 });
      p.text('x²', x / 2, x / 2, { color: C.blue, align: 'center' });
      p.text('x', x / 2, 0, { color: C.blue, align: 'center', dy: 22 });
      if (s.mode === 'whole') {
        p.rect(x, 0, s.b, x, { color: C.orange, fill: C.orange, fillAlpha: 0.25 });
        p.text('bx', x + h, x / 2, { color: C.orange, align: 'center' });
        p.text('b', x + h, 0, { color: C.orange, align: 'center', dy: 22 });
      }
      if (split) {
        p.rect(x, 0, h, x, { color: C.orange, fill: C.orange, fillAlpha: 0.25 });
        p.text('A', x + h / 2, x / 2, { color: C.orange, align: 'center', size: 12 });
        const strip = movingStrip(x, h, s.move);
        p.path(strip, { close: true, color: C.orange, fill: C.orange, fillAlpha: 0.25 });
        p.text('B', MathX.mean(strip.map(v => v[0])), MathX.mean(strip.map(v => v[1])), { color: C.orange, align: 'center', size: 12 });
        if (s.move === 1) {
          p.rect(x, x, h, h, { color: C.yellow, fill: C.yellow, fillAlpha: 0.3 * s.corner, dash: s.corner ? [] : [4, 4] });
          p.text('(b/2)²', x + h, x + h / 2, { color: C.yellow, dx: 14, size: 13 });
        }
      }
      if (s.mode === 'identity' || s.mode === 'minimum') {
        p.text('x² + bx = (x + b/2)² − (b/2)²', -1, -1.5, { color: C.yellow, size: 13 });
        if (s.mode === 'minimum') p.text('x² + 6x + 2 = (x + 3)² − 7', -1, -2.5, { color: C.yellow, size: 13 });
      }
    },
    readouts: [
      { label: 'blue area x²', value: s => s.x * s.x, digits: 2 },
      { label: 'orange area bx', value: s => s.b * s.x, digits: 2 },
      { label: 'strip width b/2', value: s => s.b / 2, digits: 2 },
      { label: 'each strip area bx/2', value: s => s.b * s.x / 2, digits: 2 },
      { label: 'corner area (b/2)²', value: s => (s.b / 2) ** 2, digits: 2 },
      { label: 'completed area (x + b/2)²', value: s => (s.x + s.b / 2) ** 2, digits: 2 },
      { label: 'x² + bx + 2 = (x + b/2)² − (b/2)² + 2', value: s => (s.x + s.b / 2) ** 2 - (s.b / 2) ** 2 + 2, digits: 2 }
    ],
    steps: [
      { title: 'What piece completes the square?', see: 'The blue square has side x and area x². We start at x = 2, one of the lesson’s checked inputs, and b = 6. What piece will complete a larger square after we add area bx?',
        say: 'A square with side x has area x squared.', enter(api) { reset(api); } },
      { title: 'Add the rectangle bx', see: 'The orange rectangle has width b and height x. Beside the blue square, it represents the term bx; with b = 6 that term is 6x. Keep x and b fixed while we rearrange the pieces.',
        say: 'The square and rectangle together have area x squared plus b x.', enter(api) { reset(api, { mode: 'whole' }); } },
      { title: 'Cut the rectangle in half', see: 'The orange rectangle is cut into equal strips A and B, each b/2 wide and x long. At b = 6, each width is 3 and each area is 3x. The cut changes no area.',
        say: 'Half of six is three, so each strip has area three x.', enter(api) { reset(api, { mode: 'split' }); } },
      { title: 'Move one strip to the top', see: 'Orange strip B lifts, turns and settles above the blue square; orange strip A stays on the right. The strips keep their shapes and areas throughout the move. When B lands, the yellow dashed outline marks the missing corner.',
        say: 'Moving a piece does not change its area.',
        enter(api) { reset(api, { mode: 'move' }); api.animate({ move: 1 }, 3000, 'inOut'); } },
      { title: 'Fill the missing corner', see: 'The yellow corner fills in to complete the large square. Each corner side is b/2, so its area is (b/2)²; for b = 6 this is 3 × 3 = 9. The large square has side x + b/2.',
        say: 'The missing area is the square of half the x coefficient.',
        enter(api) { reset(api, { mode: 'corner', move: 1 }); api.animate({ corner: 1 }, 1000, 'inOut'); } },
      { title: 'Subtract what we added', see: 'The blue and orange pieces are the completed square minus the yellow corner: x² + bx = (x + b/2)² − (b/2)². The yellow fill fades to mark that subtraction, while its outline stays. The lengths in this picture are positive; the distributive law proves the identity for all real x and b.',
        say: 'Complete the square, then subtract the area that was added.',
        enter(api) { reset(api, { mode: 'identity', move: 1, corner: 1 }); api.animate({ corner: 0 }, 1200, 'inOut'); } },
      { title: 'Read the lesson’s minimum', see: 'For the lesson’s expression, x² + 6x + 2 = (x + 3)² − 9 + 2 = (x + 3)² − 7. The algebraic square is nonnegative and becomes zero at x = −3, so the minimum is −7. The blue and orange area picture keeps positive lengths; it does not draw a negative side. Change x or b after answering the questions; the readouts follow your values.',
        say: 'X squared plus six x plus two has minimum minus seven at x equals minus three.',
        enter(api) { reset(api, { mode: 'minimum', move: 1 }); } }
    ],
    controls: [
      { key: 'x', label: 'positive side x', min: 1, max: 4, step: 0.1 },
      { key: 'b', label: 'positive coefficient b', min: 2, max: 6, step: 0.1,
        change(api) { if (api.state.mode === 'minimum') api.set({ mode: 'identity' }); } }
    ],
    predict: [
      { q: 'By hand: if b = 4, what corner area completes x² + 4x?', answer: 4, tol: 0.005, digits: 0,
        explain: 'Half of 4 is 2; the corner area is 2² = 4.',
        reveal(api) { reset(api, { b: 4, mode: 'corner', move: 1 }); api.animate({ corner: 1 }, 1000, 'inOut'); } },
      { q: 'For x² + 4x + 2, what is the minimum value over all real x?', answer: -2, tol: 0.005, digits: 0,
        explain: 'x² + 4x + 2 = (x + 2)² − 2. The square is zero at x = −2, so the minimum is −2.',
        reveal(api) { reset(api, { b: 4, mode: 'identity', move: 1 }); } }
    ]
  });
})();
