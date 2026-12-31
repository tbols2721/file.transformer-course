/* The lesson's fixed-factor pattern is (-2) times 3, 2, ..., -3. */
(function () {
  'use strict';
  const C = Viz.colors, clamp = MathX.clamp, mix = MathX.lerp;
  const n = x => clamp(Math.round(x), -8, 8), text = x => String(x).replace(/-/g, '−');
  function enter(api, mode, a, b, progress, target) {
    api.set({ mode, a, b, progress }); if (target !== undefined) api.animate({ progress: target }, 2800, 'inOut');
  }
  function trial(api) { api.set({ mode: api.state.mode === 'subtract' ? 'subtract' : 'add', progress: 1 }); }
  Viz.page({
    view: { xmin: 0, xmax: 100, ymin: 0, ymax: 60, margin: 0 },
    state: { mode: 'order', a: -7, b: -2, progress: 0 },
    draw(p, s) {
      const bounds = p.bounds(), W = bounds.xmax - bounds.xmin, H = bounds.ymax - bounds.ymin;
      const X = f => bounds.xmin + W * f, Y = f => bounds.ymin + H * f;
      const a = n(s.a), b = n(s.b), t = clamp(s.progress, 0, 2);
      p.clear();
      if (s.mode === 'pattern') {
        const count = clamp(Math.round(s.progress), 1, 7), px = value => X(0.68 + value / 6 * 0.23);
        for (let i = 0; i < count; i++) {
          const second = 3 - i, product = -2 * second, y = Y(0.86 - 0.115 * i);
          p.text('−2 × (' + text(second) + ') = ' + text(product), X(0.08), y, { color: i >= 4 ? C.yellow : C.blue, size: 15 });
          p.line(px(-6), y, px(6), y, { color: C.grid, width: 1 });
          p.line(px(0), y - H * 0.015, px(0), y + H * 0.015, { color: C.dim, width: 1 });
          p.dot(px(product), y, { color: i >= 4 ? C.yellow : C.blue, r: 5 });
          if (i) p.arrow(px(product - 2), Y(0.86 - 0.115 * (i - 1)), px(product), y, { color: C.orange, width: 2 });
        }
        p.text('Each next row adds 2 to the product.', X(0.5), Y(0.06), { color: C.orange, align: 'center', size: 13 });
        return;
      }
      const range = Math.max(8, Math.abs(a) + Math.abs(b)), px = value => X(0.5 + 0.42 * value / range), y = Y(0.46);
      p.arrow(X(0.06), y, X(0.94), y, { color: C.dim, width: 1.5 });
      for (let i = -range; i <= range; i++) p.line(px(i), y - H * 0.008, px(i), y + H * 0.008, { color: C.dim, width: 1 });
      [-range, 0, range].forEach(i => p.text(text(i), px(i), y, { color: C.dim, align: 'center', dy: 20, size: 12 }));
      p.line(px(0), Y(0.16), px(0), Y(0.84), { color: C.grid, dash: [4, 4], width: 1 });
      if (s.mode === 'order') {
        [[a, 0.77, C.teal], [b, 0.23, C.orange]].forEach(([v, h, color]) => {
          p.dot(px(v), y, { color, r: 6 }); p.line(px(v), y, px(v), Y(h), { color, dash: [3, 4], width: 1 });
          p.arrow(px(0), Y(h), px(v), Y(h), { color });
          p.text('|' + text(v) + '| = ' + Math.abs(v), (px(0) + px(v)) / 2, Y(h), { color, align: 'center', dy: -17 });
        });
        p.text('−7 < −2, but |−7| > |−2|', X(0.5), Y(0.94), { align: 'center', color: C.yellow, size: 17 });
      } else if (s.mode === 'inverse' || s.mode === 'twice') {
        const first = clamp(t, 0, 1), second = clamp(t - 1, 0, 1), moving = t <= 1 ? mix(a, -a, first) : mix(-a, a, second);
        p.dot(px(a), y, { color: C.blue, ring: true, r: 7 });
        p.arrow(px(a), Y(0.73), px(mix(a, -a, first)), Y(0.73), { color: C.orange });
        p.line(px(-a), Y(0.23), px(-a), Y(0.73), { color: C.dim, dash: [3, 4], width: 1 });
        if (s.mode === 'twice') p.arrow(px(-a), Y(0.23), px(mix(-a, a, second)), Y(0.23), { color: C.yellow });
        p.dot(px(moving), y, { color: C.yellow, r: 6 });
        p.text(text(a), px(a), y, { color: C.blue, align: 'center', dy: -20 });
        p.text(text(-a), px(-a), y, { color: C.orange, align: 'center', dy: -20 });
        p.text(s.mode === 'twice' ? '−(−3) = 3' : '3 + (−3) = 0', X(0.5), Y(0.94), { color: C.yellow, align: 'center', size: 18 });
        p.text(s.mode === 'twice' ? 'Reflect twice: return to the start.' : 'Reflect through zero: the additive inverse.', X(0.5), Y(0.07), { color: C.dim, align: 'center', size: 13 });
      } else {
        const move = s.mode === 'subtract' ? -b : b, now = a + move * clamp(t, 0, 1), result = a + move;
        p.dot(px(a), y, { color: C.blue, ring: true, r: 7 });
        p.arrow(px(a), Y(0.72), px(now), Y(0.72), { color: C.orange, width: 3 });
        p.line(px(now), Y(0.72), px(now), y, { color: C.yellow, dash: [4, 4], width: 1 });
        p.dot(px(now), y, { color: C.yellow, r: 6 });
        p.text('start ' + text(a), px(a), y, { color: C.blue, align: 'center', dy: -18 });
        p.text('end ' + text(result), px(result), Y(0.20), { color: C.yellow, align: 'center' });
        p.text(text(a) + (s.mode === 'subtract' ? ' − (' : ' + (') + text(b) + ') = ' + text(result), X(0.5), Y(0.94), { color: C.yellow, align: 'center', size: 18 });
        p.text('Orange move: ' + text(move) + '; length ' + Math.abs(move), X(0.5), Y(0.07), { color: C.orange, align: 'center', size: 13 });
      }
    },
    readouts: [
      { label: 'start a', value: s => n(s.a), digits: 0 },
      { label: 'absolute value |a|', value: s => Math.abs(n(s.a)), digits: 0 },
      { label: 'addition a + b', value: s => n(s.a) + n(s.b), digits: 0 },
      { label: 'subtraction a − b', value: s => n(s.a) - n(s.b), digits: 0 },
      { label: 'last product in pattern', value: s => s.mode === 'pattern' ? text(-2 * (4 - clamp(Math.round(s.progress), 1, 7))) : '—' }
    ],
    steps: [
      { title: 'Position or distance?', see: 'Which is smaller: −7 or −2? The teal point at −7 lies left of the orange point at −2, so its signed value is smaller. The teal distance from zero is 7; the orange distance is 2. Absolute value measures distance, which has the opposite order here.', say: 'negative seven is less than negative two, but its absolute value is greater.', enter(api) { enter(api, 'order', -7, -2, 0); } },
      { title: 'Reflect to find the inverse', see: 'The blue ring marks 3; the yellow point moves to its mirror at −3, guided by the orange arrow. The grey dashed line through zero marks the mirror. These positions are equally far from zero on opposite sides, and 3 + (−3) = 0.', say: 'the additive inverse of three is negative three.', enter(api) { enter(api, 'inverse', 3, -3, 0, 1); } },
      { title: 'Adding is a directed move', see: 'Start at the blue ring at 3. Adding −5 sends the orange arrow left by 5, and the yellow point ends at −2. The zero of the line stays fixed.', say: 'three plus negative five equals negative two.', enter(api) { enter(api, 'add', 3, -5, 0, 1); } },
      { title: 'Add a negative number', see: 'Start at 4 and add −3. The orange arrow moves left by 3, ending at the yellow point at 1. Adding a negative number decreases the signed value.', say: 'four plus negative three equals one.', enter(api) { enter(api, 'add', 4, -3, 0, 1); } },
      { title: 'Subtract the same negative number', see: 'Keep the start at 4, but subtract −3. Subtraction adds the inverse, so the orange arrow now moves right by 3 and ends at 7. In symbols, a − b = a + (−b).', say: 'four minus negative three equals four plus three, which is seven.', enter(api) { enter(api, 'subtract', 4, -3, 0, 1); } },
      { title: 'The lesson’s product pattern', see: 'Hold the first factor at −2 as the lesson does. The blue rows lower the second factor through 3, 2, 1 and 0; the products are −6, −4, −2 and 0. The orange arrows show that each product rises by 2.', say: 'lowering the second factor by one raises this product by two.', enter(api) { enter(api, 'pattern', -2, 3, 1, 4); } },
      { title: 'Continue through zero', see: 'The yellow rows extend the second factor to −1, −2 and −3, giving products 2, 4 and 6. The distributive law forces the same increment; the visual pattern alone is not a proof. Thus (−2) × (−3) = 6.', say: 'negative two times negative three equals six.', enter(api) { enter(api, 'pattern', -2, 3, 4, 7); } },
      { title: 'Two reflections return the position', see: 'Multiplication by −1 reflects a position through zero. Follow 3 to −3 along the orange arrow, then back to 3 along the yellow arrow. The two reflections give −(−3) = 3.', say: 'the inverse of the inverse of three is three.', enter(api) { enter(api, 'twice', 3, -3, 0, 2); } }
    ],
    controls: [
      { key: 'a', label: 'start a (try a move)', min: -8, max: 8, step: 1, change: trial },
      { key: 'b', label: 'number b (try a move)', min: -8, max: 8, step: 1, change: trial },
      { key: 'mode', label: 'operation for your numbers', type: 'choice', options: [['add', 'add b'], ['subtract', 'subtract b']], change: trial },
      { type: 'button', label: 'Replay the move', click(api) { trial(api); api.set({ progress: 0 }); api.animate({ progress: 1 }, 1800, 'inOut'); } }
    ],
    predict: [
      { q: 'By hand: starting at −8 and adding 3, where do you finish?', answer: -5, tol: 0, digits: 0, explain: 'Move right by 3: −8 + 3 = −5. The magnitude is 8 − 3 = 5, with the negative sign.', reveal(api) { enter(api, 'add', -8, 3, 0, 1); } },
      { q: 'By hand: what is (−2) × (−3)?', answer: 6, tol: 0, digits: 0, explain: '(−2) × (3 + (−3)) = 0. Distributing gives −6 + (−2) × (−3) = 0, so the missing product is 6.', reveal(api) { enter(api, 'pattern', -2, 3, 4, 7); } }
    ]
  });
})();
