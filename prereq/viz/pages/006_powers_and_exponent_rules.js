/* Lesson 006: count factors, continue division, then move factors of ten. */
(function () {
  'use strict';
  const C = Viz.colors, integer = (x, lo, hi) => MathX.clamp(Math.round(x), lo, hi);
  const sup = n => String(n).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'['0123456789'.indexOf(c)] || '⁻').join('');
  const num = x => x.toFixed(9).replace(/\.?0+$/, '').replace('-', '−');
  const base = s => integer(s.base, 2, 5), exponent = s => integer(s.exponent, -3, 4), shift = s => integer(s.shift, -4, 4);
  const quantity = s => s.small ? 0.00072 : 45000;
  const initial = { mode: 'factors', base: 2, motion: 0, exponent: 4, shift: 0, small: false };
  function start(api, mode, values) { api.set(Object.assign({}, initial, { mode }, values)); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 12 }, state: initial,
    draw(p, s) {
      p.clear();
      const b = p.bounds(), X = t => MathX.lerp(b.xmin, b.xmax, t), Y = t => MathX.lerp(b.ymin, b.ymax, t);
      const a = base(s), e = exponent(s), k = shift(s), t = MathX.clamp(s.motion, 0, 1);
      const text = (v, x, y, color = C.text, size = 16) => p.text(v, X(x), Y(y), { color, size, align: 'center' });
      const box = (x, y, color, alpha = 1) => p.rect(X(x - 0.035), Y(y - 0.055), X(x + 0.035) - X(x - 0.035), Y(y + 0.055) - Y(y - 0.055), { color, fill: color, fillAlpha: 0.15 * alpha, alpha });
      const row = (n, y, color, x0 = 0.18) => { for (let i = 0; i < n; i++) { box(x0 + i * 0.14, y, color); text(String(a), x0 + i * 0.14, y, color); if (i) text('×', x0 + i * 0.14 - 0.07, y, C.dim, 12); } };
      if (s.mode === 'ladder') {
        for (let j = 0; j < 8; j++) {
          const n = j - 3, x = 0.09 + j * 0.117, active = n >= e;
          box(x, 0.55, n === e ? C.yellow : C.blue, active ? 1 : 0.15);
          if (active) text(a + sup(n) + ' = ' + (n < 0 ? '1/' + a ** -n : a ** n), x, j % 2 ? 0.72 : 0.35, n === e ? C.yellow : C.blue, 13);
        }
        p.arrow(X(0.89), Y(0.18), X(0.1), Y(0.18), { color: C.yellow });
        text('each step left: ÷ ' + a, 0.5, 0.1, C.yellow);
      } else if (s.mode === 'scale' || s.mode === 'decimal') {
        const at = n => X(0.09 + (n + 9) / 18 * 0.82), y = Y(0.53);
        p.line(at(-9), y, at(9), y, { color: C.blue });
        for (let j = -9; j <= 9; j++) p.line(at(j), Y(0.51), at(j), Y(0.55), { color: C.dim, width: 1 });
        if (s.mode === 'scale') {
          const values = [1e-9, 0.00072, 1, 600, 45000, 2e7];
          values.forEach((v, i) => {
            const yy = i % 2 ? 0.73 : 0.32, x = at(Math.log10(v));
            p.line(x, y, x, Y(yy), { color: C.dim, width: 1 }); p.dot(x, y, { color: C.yellow });
            p.text(num(v), x, Y(yy), { color: C.yellow, align: 'center', dy: i % 2 ? -12 : 12 });
          });
          for (const k of [-9, 0, 9]) p.text('10' + sup(k), at(k), Y(0.13), { color: C.dim, align: 'center', size: 13 });
        } else {
          const v = quantity(s), coefficient = v / 10 ** k;
          p.dot(at(Math.log10(v)), y, { color: C.yellow, r: 7 });
          p.dot(at(k), y, { color: C.teal, r: 5 });
          p.arrow(at(k), Y(0.40), at(Math.log10(v)), Y(0.40), { color: C.teal });
          text(num(v) + ' = ' + num(coefficient) + ' × 10' + sup(k), 0.5, 0.86, C.yellow, 20);
          text('coefficient ' + num(coefficient), 0.5, 0.68, C.teal);
          text('exponent ' + num(k) + ': tick 10' + sup(k), 0.5, 0.26, C.teal);
          text(coefficient >= 1 && coefficient < 10 ? '1 ≤ c < 10: scientific notation' : 'move the decimal until 1 ≤ c < 10', 0.5, 0.12, C.yellow);
        }
      } else if (s.mode === 'add') {
        text(a + '² + ' + a + '³', 0.5, 0.85, C.blue, 23);
        row(2, 0.68, C.teal); row(3, 0.40, C.orange);
        text(a ** 2 + ' + ' + a ** 3 + ' = ' + (a ** 2 + a ** 3) + ' ≠ ' + a ** 5, 0.5, 0.14, C.yellow, 21);
      } else {
        const mode = s.mode;
        if (mode === 'factors') { row(4, 0.53, C.blue, 0.29); text(a + '⁴: four equal factors', 0.5, 0.85, C.blue); }
        if (mode === 'join') {
          row(3, 0.68 - t * 0.15, C.teal);
          row(2, 0.28 + t * 0.25, C.orange, 0.18 + t * 0.42);
          if (t > 0.99) text('×', 0.53, 0.53, C.dim, 12);
          text(a + '³ × ' + a + '² = ' + a + '⁵', 0.5, 0.88, C.yellow);
        }
        if (mode === 'groups') {
          row(3, 0.68, C.teal); row(3, 0.28 + t * 0.12, C.orange);
          text('(' + a + '³)² = ' + a + '⁶', 0.5, 0.88, C.yellow);
        }
        if (mode === 'cancel') {
          row(5, 0.68, C.teal); row(3, 0.36, C.orange);
          p.line(X(0.12), Y(0.52), X(0.80), Y(0.52), { color: C.dim });
          for (let i = 0; i < 3; i++) for (const y of [0.68, 0.36]) p.line(X(0.14 + i * 0.14), Y(y - 0.07), X(0.14 + i * 0.14 + 0.08 * t), Y(y - 0.07 + 0.14 * t), { color: C.yellow });
          text(a + '⁵ ÷ ' + a + '³ = ' + a + '²', 0.5, 0.88, C.yellow);
        }
        const value = mode === 'factors' ? a ** 4 : mode === 'join' ? a ** 5 : mode === 'groups' ? a ** 6 : a ** 2;
        text('value = ' + value, 0.5, 0.12, C.yellow, 20);
      }
    },
    readouts: [
      { label: 'base a', value: s => base(s), digits: 0 },
      { label: 'value', value: s => s.mode === 'ladder' ? num(base(s) ** exponent(s)) : s.mode === 'decimal' ? num(quantity(s)) : s.mode === 'scale' ? 'logarithmic axis' : s.mode === 'add' ? num(base(s) ** 2 + base(s) ** 3) : num(base(s) ** ({ factors: 4, join: 5, groups: 6, cancel: 2 }[s.mode] || 4)) },
      { label: 'power', value: s => s.mode === 'ladder' ? exponent(s) : s.mode === 'decimal' ? 'c = ' + num(quantity(s) / 10 ** shift(s)) + ', k = ' + shift(s) : s.mode === 'scale' ? 'one tick: × 10' : s.mode === 'add' ? 'keep exponents separate' : 'one box per factor', digits: 0 }
    ],
    steps: [
      { title: 'What does a power abbreviate?', see: 'The blue row has four equal factors of 2, so 2⁴ = 16. Each box is a factor, not an amount of area. How can counting these factors explain the exponent rules?', say: 'two to the fourth means four factors of two.', enter(api) { start(api, 'factors'); } },
      { title: 'Join the rows', see: 'The teal row is 2³ and the orange row is 2². The orange factors move beside the teal factors while the base stays 2. There are now five factors: 2³ × 2² = 2⁵ = 32.', say: 'multiply powers of the same base by adding their exponents.', enter(api) { start(api, 'join'); api.animate({ motion: 1 }, 1600, 'inOut'); } },
      { title: 'Repeat a whole group', see: 'The teal and orange rows are two copies of the same group of three factors. Bringing the rows together gives six factors: (2³)² = 2⁶ = 64.', say: 'two groups of three factors give six factors.', enter(api) { start(api, 'groups'); api.animate({ motion: 1 }, 1200, 'inOut'); } },
      { title: 'Cancel only nonzero factors', see: 'Five teal factors sit above three orange factors. Yellow strokes cancel three pairs, leaving two factors above and the product 1 below: 2⁵ ÷ 2³ = 2² = 4. This division rule requires a nonzero base.', say: 'divide powers of the same nonzero base by subtracting their exponents.', enter(api) { start(api, 'cancel'); api.animate({ motion: 1 }, 1600, 'inOut'); } },
      { title: 'Addition has no joining rule', see: 'These rows are added as two numbers, not multiplied as one row of factors. The yellow answer is 2² + 2³ = 4 + 8 = 12, which is not 2⁵ = 32.', say: 'adding powers does not let me add the exponents.', enter(api) { start(api, 'add'); } },
      { title: 'Keep dividing past exponent one', see: 'The blue boxes are places on the exponent ladder; yellow marks the current place. Starting at 2⁴ = 16, each step left divides by 2, through 8, 4, 2, 1, 1/2, 1/4 and 1/8. The values stay positive: 2⁰ = 1 and 2⁻³ = 1/8.', say: 'a negative exponent takes a reciprocal, not a negative value.', enter(api) { start(api, 'ladder'); api.animate({ exponent: -3 }, 3200, 'inOut'); } },
      { title: 'A strip of powers of ten', see: 'Every tick on the blue strip is a power of ten; equal gaps multiply the value by ten. Yellow points place the lesson’s positive quantities: 0.000000001, 0.00072, 1, 600, 45000 and 20000000. This is a logarithmic scale, so the coefficient is not a linear fraction of the gap.', say: 'one step between powers of ten changes the scale by a factor of ten.', enter(api) { start(api, 'scale'); } },
      { title: 'Move a factor of ten, keep the number', see: 'The yellow point stays at 45000 while the teal power-of-ten tick moves. Dividing the coefficient by ten and adding one to the exponent keeps c × 10ᵏ unchanged; at the end, 45000 = 4.5 × 10⁴. For these positive quantities, scientific notation requires 1 ≤ c < 10; choose the small number to try 0.00072 = 7.2 × 10⁻⁴.', say: 'four point five times ten to the fourth is forty-five thousand.', enter(api) { start(api, 'decimal'); api.animate({ shift: 4 }, 3000, 'inOut'); } }
    ],
    controls: [
      { key: 'base', label: 'base a for the factor pictures', min: 2, max: 5, step: 1 },
      { key: 'exponent', label: 'ladder exponent (opens the ladder)', min: -3, max: 4, step: 1, change(api) { api.set({ mode: 'ladder' }); } },
      { key: 'shift', label: 'decimal shifts k (opens scientific notation)', min: -4, max: 4, step: 1, change(api) { api.set({ mode: 'decimal' }); } },
      { key: 'small', label: 'use 0.00072 instead of 45000', type: 'check', change(api) { api.set({ mode: 'decimal', shift: 0 }); api.animate({ shift: api.state.small ? -4 : 4 }, 2400, 'inOut'); } }
    ],
    predict: [
      { q: 'By hand: what is 2⁵ ÷ 2³?', answer: 4, tol: 0.001, digits: 0, explain: 'Cancel three nonzero factors: 2⁵ ÷ 2³ = 2² = 4.', reveal(api) { api.goto(3); } },
      { q: 'What exponent k makes 0.00072 = 7.2 × 10ᵏ?', answer: -4, tol: 0.001, digits: 0, explain: '7.2 ÷ 10000 = 0.00072, so the exponent is −4.', reveal(api) { api.goto(7); start(api, 'decimal', { small: true }); api.animate({ shift: -4 }, 2400, 'inOut'); } }
    ]
  });
})();
