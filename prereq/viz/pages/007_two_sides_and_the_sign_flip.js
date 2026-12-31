/* Lesson 007: the solution set survives reversible operations on both sides. */
(function () {
  'use strict';
  const C = Viz.colors, base = { mode: 'equation', shift: 0, factor: 1, move: 0, flip: 0, x: 2, mark: false };
  const start = (api, values) => api.set(Object.assign({}, base, values));
  const num = x => Viz.fmt(x, 2).replace('-', '−');
  const inequality = s => s.mode === 'strict' || s.mode === 'closed';
  function lines(s) {
    if (s.mode === 'both') {
      const subtract = MathX.clamp(s.move, 0, 1), add = 9 * MathX.clamp(s.move - 1, 0, 1);
      const k = 1 - 2 / 3 * MathX.clamp(s.move - 2, 0, 1);
      return [(2 - 2 * subtract) * k, (6 + add) * k, (5 - 2 * subtract) * k, (-9 + add) * k];
    }
    if (s.mode === 'none' || s.mode === 'all') return [2, 3, 2, s.mode === 'none' ? 4 : 3];
    if (inequality(s)) {
      const k = multiplier(s);
      return s.mode === 'strict' ? [2 * k, k, 0, 7 * k] : [-3 * k, 0, 0, 12 * k];
    }
    return [3 * s.factor, (2 + s.shift) * s.factor, 0, (11 + s.shift) * s.factor];
  }
  const multiplier = s => 1 - (s.mode === 'closed' ? 4 / 3 : 2) * s.flip;
  // Words for the two examples that a button or a revealed answer shows outside the eight steps.
  const SAY_CLOSED = 'Divide both sides by negative three and reverse the comparison: x is less than or equal to negative four.';
  const tellClosed = (api, moving) => api.tell('Try it: −3x ≥ 12',
    (moving ? 'Teal starts as y = −3x and orange as y = 12. Dividing both sides by −3 turns teal into y = x and orange into y = −4. On the way the multiplier passes through zero, which collapses both lines and is not an equivalent step. At the end, t' : 'This is −3x ≥ 12 after both sides were divided by −3: teal is y = x and orange is y = −4. T') +
    'eal is at or below orange exactly on the yellow interval (−∞, −4], so the comparison has reversed: x ≤ −4. The filled endpoint includes −4, where the original reads 12 ≥ 12.', SAY_CLOSED);
  const relation = s => !inequality(s) ? '=' : Math.abs(multiplier(s)) < 1e-8 ? 'zero: information lost' : s.mode === 'strict' ? (multiplier(s) > 0 ? '<' : '>') : (multiplier(s) > 0 ? '≥' : '≤');
  function clipped(p, a, b, lo, hi, low, high, options) {
    if (Math.abs(a) < 1e-10) { if (b >= low && b <= high) p.line(lo, b, hi, b, options); return; }
    const q = [(low - b) / a, (high - b) / a].sort((u, v) => u - v);
    const from = Math.max(lo, q[0]), to = Math.min(hi, q[1]);
    if (from <= to) p.line(from, a * from + b, to, a * to + b, options);
  }
  Viz.page({
    view: { xmin: -8, xmax: 8, ymin: -20, ymax: 28, margin: 24 }, state: base,
    draw(p, s) {
      p.clear().grid({ step: 4 }).axes({ step: 4, xlabel: 'x', ylabel: 'y' });
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      const lo = b.xmin + 0.08 * w, hi = b.xmax - 0.08 * w, low = b.ymin + 0.14 * h, high = b.ymax - 0.18 * h;
      const [a, d, c, e] = lines(s);
      clipped(p, a, d, lo, hi, low, high, { color: C.teal, width: 5 });
      clipped(p, c, e, lo, hi, low, high, { color: C.orange, width: 2, dash: [8, 5] });
      p.text('left: ' + num(a) + 'x + (' + num(d) + ')', lo, b.ymax - 0.05 * h, { color: C.teal, size: 13 });
      p.text('right: ' + num(c) + 'x + (' + num(e) + ')', lo, b.ymax - 0.11 * h, { color: C.orange, size: 13 });
      [a * s.x + d, c * s.x + e].forEach((y, i) => { if (y >= low && y <= high) p.dot(s.x, y, { color: i ? C.orange : C.teal, r: i ? 4 : 6 }); });
      let caption = 'compare the two heights at the same x';
      if (inequality(s)) {
        const end = s.mode === 'strict' ? 3 : -4;
        p.arrow(end, 0, lo, 0, { color: C.yellow, width: 5 });
        p.dot(end, 0, { color: s.mode === 'strict' ? C.bg : C.yellow, r: 6 });
        if (s.mode === 'strict') p.dot(end, 0, { color: C.yellow, ring: true, r: 6 });
        p.text(s.mode === 'strict' ? '(−∞, 3)' : '(−∞, −4]', (lo + end) / 2, 0, { color: C.yellow, align: 'center', dy: -22 });
        caption = Math.abs(multiplier(s)) < 1e-8 ? 'zero multiplier: not an equivalent inequality' : 'current comparison: left ' + relation(s) + ' right';
      } else if (s.mode === 'none') caption = 'parallel lines: no solution';
      else if (s.mode === 'all') caption = 'coincident lines: every real x';
      else if (s.mark) {
        const x = (e - d) / (a - c), y = a * x + d;
        p.line(x, 0, x, y, { color: C.yellow, width: 1, dash: [3, 4] });
        p.dot(x, y, { color: C.yellow, r: 6 });
        p.text('x = ' + num(x), x, 0, { color: C.yellow, dx: 8, dy: 24 });
        caption = s.mode === 'both' ? 'subtract 2x → add 9 → divide by 3' : 'same crossing x; different crossing height';
      }
      p.text(caption, 0, b.ymin + 0.06 * h, { color: C.yellow, align: 'left', dx: 12, size: 13 });   // starts right of the axis numbers
    },
    readouts: [
      { label: 'test input x', value: s => s.x, digits: 2 },
      { label: 'left side at x', value: s => { const v = lines(s); return v[0] * s.x + v[1]; }, digits: 2 },
      { label: 'right side at x', value: s => { const v = lines(s); return v[2] * s.x + v[3]; }, digits: 2 },
      { label: 'comparison / multiplier', value: s => relation(s) + (inequality(s) ? ' / ' + num(multiplier(s)) : '') }
    ],
    steps: [
      { title: 'When do both recipes agree?', see: 'The solid teal line is y = 3x + 2; the dashed orange line is y = 11. At what input x do their heights agree? The small coloured dots test the input chosen by the slider.',
        say: 'An equation asks where the left and right sides have the same value.', enter(api) { start(api, {}); } },
      { title: 'Subtract the same number', see: 'Both lines move down by 2, becoming y = 3x and y = 9. The yellow crossing moves from height 11 to height 9 while its x stays 3. Adding 2 back would undo the move.',
        say: 'Subtract two from both sides; the solution stays three.', enter(api) { start(api, { mark: true }); api.animate({ shift: -2 }, 1500, 'inOut'); } },
      { title: 'Divide both entire sides', see: 'Divide both heights by 3: teal becomes y = x and orange becomes y = 3. The yellow crossing moves down to height 3 and still has x = 3. The divisor is nonzero, so multiplying by 3 undoes this move.',
        say: 'Three x equals nine becomes x equals three.', enter(api) { start(api, { shift: -2, mark: true }); api.animate({ factor: 1 / 3 }, 1600, 'inOut'); } },
      { title: 'Variables on both sides', see: 'Start with teal y = 2(x + 3) and orange y = 5x − 9; their crossing is (5, 16). Subtract 2x from both sides, add 9 to both, then divide both by 3. The lines finish as y = 5 and y = x, and the yellow crossing keeps x = 5 throughout.',
        say: 'The same reversible move on both sides keeps the solution set.', enter(api) { start(api, { mode: 'both', mark: true }); api.animate({ move: 3 }, 3600, 'inOut'); } },
      { title: 'No crossing', see: 'Teal is y = 2x + 3 and orange is y = 2x + 4. The lines have the same slope and differ in height by 1 at every x. Subtracting 2x would give 3 = 4, so there is no solution.',
        say: 'Parallel lines with different heights never cross.', enter(api) { start(api, { mode: 'none' }); } },
      { title: 'Every input works', see: 'Both sides now equal 2x + 3. The orange dashes lie on the wider teal line, so both colours mark the same line. Subtracting 2x gives 3 = 3: every real x works, not just x = 3.',
        say: 'Identical expressions agree at every allowed input.', enter(api) { start(api, { mode: 'all' }); } },
      { title: 'An inequality selects an interval', see: 'Teal is y = 2x + 1 and orange is y = 7. Teal lies below orange exactly when x < 3, shown by the yellow interval (−∞, 3) on the x-axis. The open endpoint excludes 3, where the two heights are equal.',
        say: 'Two x plus one is less than seven exactly when x is less than three.', enter(api) { start(api, { mode: 'strict' }); } },
      { title: 'Turn the lines over and flip the sign', see: 'Negating both sides turns teal into y = −2x − 1 and orange into y = −7. On the same yellow interval x < 3, teal is now above orange, so the equivalent comparison is −2x − 1 > −7. The motion passes through a zero multiplier, which collapses the lines and is not an equivalent algebra step. The endpoints show the reversible operation: multiply by −1 and reverse the sign.',
        say: 'Multiplying both sides by a negative number reverses the comparison and keeps the solution interval.', enter(api) { start(api, { mode: 'strict' }); api.animate({ flip: 1 }, 2200, 'inOut'); } }
    ],
    controls: [
      { key: 'x', label: 'input x to test on both lines', min: -6, max: 6, step: 0.1, digits: 1 },
      { type: 'button', label: 'Try −3x ≥ 12: divide by −3', click(api) { start(api, { mode: 'closed', x: -5 }); api.animate({ flip: 1 }, 2200, 'inOut'); tellClosed(api, true); } }
    ],
    predict: [
      { q: 'Before solving 3x + 2 = 11: what is x after subtracting 2 and dividing by 3?', answer: 3, tol: 0.005, digits: 0,
        explain: '3x = 11 − 2 = 9, then x = 9/3 = 3.', reveal(api) { start(api, { shift: -2, factor: 1 / 3, mark: true, x: 3 });
          api.tell('Answer shown: 3x + 2 = 11', 'After subtracting 2 from both sides and dividing both by 3, teal is y = x and orange is y = 3. They cross at x = 3, the same x at which y = 3x + 2 and y = 11 cross.', 'Three x plus two equals eleven exactly when x equals three.'); } },
      { q: 'Before trying −3x ≥ 12: what is the included endpoint of its solution interval?', answer: -4, tol: 0.005, digits: 0,
        explain: 'Divide by −3 and reverse ≥ to ≤: x ≤ 12/(−3) = −4. The solution interval is (−∞, −4].', reveal(api) { start(api, { mode: 'closed', flip: 1, x: -4 }); tellClosed(api, false); } }
    ]
  });
})();
