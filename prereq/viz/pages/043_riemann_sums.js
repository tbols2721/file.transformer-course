/* Lesson 043: the area under y = x^2 from 0 to 1, trapped between the lower sum L_n and the upper sum U_n. */
(function () {
  'use strict';
  const C = Viz.colors, f = x => x * x, A = 0, B = 1, EXACT = 1 / 3;
  const sum = (n, rule) => MathX.riemann(f, A, B, n, rule);

  Viz.page({
    view: { xmin: -0.12, xmax: 1.18, ymin: -0.1, ymax: 1.14 },
    state: { n: 4, rule: 'left', boxes: 0, both: false },
    draw(p, s) {
      const n = Math.max(1, Math.round(s.n)), dx = (B - A) / n;
      p.clear().grid({ step: 0.25 }).axes({ step: 0.25, xlabel: 'x', ylabel: 'y' });
      // the region whose area is asked for
      const region = [[A, 0]]; for (let i = 0; i <= 120; i++) { const x = A + (B - A) * i / 120; region.push([x, f(x)]); } region.push([B, 0]);
      p.path(region, { close: true, fill: C.blue, fillAlpha: 0.10, width: 0 });
      if (s.boxes > 0.01) {
        const rules = s.both ? ['right', 'left'] : [s.rule];
        rules.forEach(rule => {
          const shift = rule === 'right' ? 1 : rule === 'mid' ? 0.5 : 0, color = rule === 'left' ? C.teal : rule === 'right' ? C.orange : C.purple;
          for (let i = 0; i < n; i++) {
            const x = A + i * dx, h = f(x + shift * dx) * s.boxes;
            p.rect(x, 0, dx, h, { fill: color, fillAlpha: s.both ? 0.22 : 0.32, color: color, width: n > 60 ? 0.5 : 1.2, alpha: 0.9 });
            if (n <= 16 && s.boxes > 0.99 && !s.both) p.dot(x + shift * dx, f(x + shift * dx), { color: color, r: 3.5 });
          }
        });
      }
      p.fn(f, { color: C.blue, width: 3, from: -0.12, to: 1.06 });
      p.text('y = x²', 1.0, 1.08, { color: C.blue, size: 16, italic: true, align: 'right', dx: -10 });
      p.line(B, 0, B, f(B), { color: C.dim, dash: [4, 4], width: 1 });
      if (s.boxes > 0.01 && n <= 8) p.text('width 1/' + n, A + dx / 2, 0, { color: C.dim, size: 12, align: 'center', dy: 30 });
    },
    readouts: [
      { label: 'pieces n', value: s => String(Math.max(1, Math.round(s.n))) },
      { label: 'lower sum Lₙ (left corners)', value: s => sum(Math.max(1, Math.round(s.n)), 'left'), digits: 5 },
      { label: 'upper sum Uₙ (right corners)', value: s => sum(Math.max(1, Math.round(s.n)), 'right'), digits: 5 },
      { label: 'gap Uₙ − Lₙ = 1/n', value: s => 1 / Math.max(1, Math.round(s.n)), digits: 5 },
      { label: 'the integral, 1/3', value: () => EXACT, digits: 5 }
    ],
    steps: [
      { title: 'The question', see: 'The shaded region lies under the curve y = x², above the x-axis, between x = 0 and x = 1. How much area is that? No formula for the area of a curved region is allowed yet.',
        say: 'the area under y equals x squared, from x equals zero to x equals one.',
        enter(api) { api.set({ both: false, rule: 'left', n: 4 }); api.animate({ boxes: 0 }, 400); } },
      { title: 'Four pieces, heights taken at the left corners', see: 'Cut the interval into 4 pieces of width 1/4. On each piece stand a rectangle whose height is the curve at the LEFT end (the dots). The curve rises, so on each piece that is its lowest value and the rectangle stays under the curve. This is the lower sum L₄ = 0.21875: too small.',
        say: 'the lower sum with four pieces is zero point two one eight seven five, and it is less than the area.',
        enter(api) { api.set({ both: false, rule: 'left', n: 4 }); api.animate({ boxes: 1 }, 900); } },
      { title: 'The same four pieces, heights at the right corners', see: 'Now each height is the curve at the RIGHT end, its highest value on the piece. Every rectangle pokes above the curve. This is the upper sum U₄ = 0.46875: too big. The area is trapped: 0.21875 < area < 0.46875.',
        say: 'the upper sum with four pieces is zero point four six eight seven five, and it is more than the area.',
        enter(api) { api.set({ both: false, rule: 'right', n: 4, boxes: 0 }); api.animate({ boxes: 1 }, 900); } },
      { title: 'The gap between the two sums', see: 'Both sums are drawn. They differ only by the orange pieces above the teal ones. Slide those pieces sideways into one column (the figure in the lesson does this for n = 8): the column has width 1/4 and height f(1) − f(0) = 1, so the gap is 1/4. For n pieces it is 1/n.',
        say: 'U n minus L n equals f of one minus f of zero, times the width of one piece: one over n.',
        enter(api) { api.set({ both: true, rule: 'left', n: 4, boxes: 1 }); } },
      { title: 'More pieces: the gap shrinks', see: 'Watch n grow from 4 to 64. The gap 1/n falls from 0.25 to 0.015625, and both sums close in on one number.',
        say: 'as n grows, the gap one over n goes to zero.',
        enter(api) { api.set({ both: true, rule: 'left', boxes: 1, n: 4 }); api.animate({ n: 64 }, 3500, 'inOut'); } },
      { title: 'The limit is the integral', see: 'With n = 200 the two sums are 0.33084 and 0.33584, only 0.005 apart. Exactly one number lies above every lower sum and below every upper sum. That number, 1/3, is what the symbol ∫₀¹ x² dx means.',
        say: 'the integral from zero to one of x squared d x equals one third.',
        enter(api) { api.set({ both: true, rule: 'left', boxes: 1 }); api.animate({ n: 200 }, 2500, 'inOut'); } }
    ],
    controls: [
      { key: 'n', label: 'number of pieces n', min: 1, max: 200, step: 1, change(api) { api.state.boxes = 1; } },
      { key: 'rule', label: 'height taken at', type: 'choice', options: [['left', 'the left corner (lower sum)'], ['right', 'the right corner (upper sum)'], ['mid', 'the midpoint']], change(api) { api.state.both = false; api.state.boxes = 1; } },
      { key: 'both', label: 'show lower and upper together', type: 'check' }
    ],
    predict: [
      { q: 'By hand: n = 8 pieces, left corners. The width is 1/8 and the heights are (i/8)² for i = 0 … 7. What is the lower sum L₈, as a decimal?', answer: () => sum(8, 'left'), tol: 0.005, digits: 7,
        explain: '(0 + 1 + 4 + 9 + 16 + 25 + 36 + 49)/8³ = 140/512 = 35/128.', reveal(api) { api.set({ both: false, rule: 'left', boxes: 1 }); api.animate({ n: 8 }, 800); } },
      { q: 'How many pieces make the gap between the upper sum and the lower sum equal to 0.01?', answer: 100, tol: 0.5, digits: 0,
        explain: 'The gap is 1/n, and 1/n = 0.01 gives n = 100.', reveal(api) { api.set({ both: true, boxes: 1 }); api.animate({ n: 100 }, 1500); } }
    ]
  });
})();
