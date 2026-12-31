/* Equal lengths, equal part sizes, and a part of a part. */
(function () {
  'use strict';
  const C = Viz.colors, clamp = MathX.clamp, integer = (x, lo, hi) => clamp(Math.round(x), lo, hi);
  const gcd = (a, b) => { while (b) { const r = a % b; a = b; b = r; } return a; };
  const fraction = (a, b) => { const g = gcd(Math.abs(a), b); return (a / g + '/' + b / g).replace(/-/g, '−'); };
  function numbers(s) {
    const b = integer(s.b, 1, 6), d = integer(s.d, 1, 6), a = integer(s.a, 0, b), c = integer(s.c, 0, d), k = integer(s.k, 1, 6);
    const common = b * d / gcd(b, d); return { a, b, c, d, k, common, first: a * common / b, second: c * common / d };
  }
  function enter(api, mode, a, b, c, d, k, phase, target) {
    api.set({ mode, a, b, c, d, k, phase }); if (target !== undefined) api.animate({ phase: target }, 2200, 'inOut');
  }
  function normalize(api) { const v = numbers(api.state); api.set({ a: v.a, b: v.b, c: v.c, d: v.d, k: v.k }); }
  Viz.page({
    view: { xmin: 0, xmax: 100, ymin: 0, ymax: 60, equal: true, margin: 0 },
    state: { mode: 'equivalent', a: 3, b: 4, c: 1, d: 2, k: 2, phase: 0 },
    draw(p, s) {
      const bounds = p.bounds(), W = bounds.xmax - bounds.xmin, H = bounds.ymax - bounds.ymin;
      const X = f => bounds.xmin + W * f, Y = f => bounds.ymin + H * f;
      // All counts are rounded and clamped here, including values between animation endpoints.
      const { a, b, c, d, k, common, first, second } = numbers(s), phase = clamp(s.phase, 0, 1);
      const label = (str, x, y, color = C.dim, dy = 0) => p.text(str, x, y, { color, dy, align: 'center', size: 14 });
      const cuts = (x, y, w, h, count, progress = 1) => {
        for (let i = 1; i < count; i++) p.line(x + w * i / count, y, x + w * i / count, y + h * progress, { color: C.dim, width: count > 24 ? 0.5 : 1 });
      };
      const bar = (x, y, w, h, count, amount, color) => {
        if (amount > 0) p.rect(x, y, w * amount, h, { fill: color, fillAlpha: 0.35, width: 0 });
        p.rect(x, y, w, h, { color: C.blue, width: 1.3 }); cuts(x, y, w, h, count);
      };
      p.clear();
      if (s.mode === 'equivalent') {
        const x = X(0.10), w = W * 0.80, h = H * 0.14;
        bar(x, Y(0.66), w, h, b, a / b, C.teal); label(a + '/' + b, X(0.5), Y(0.87), C.teal);
        if (phase > 0) {
          bar(x, Y(0.27), w, h, b, a / b, C.teal); cuts(x, Y(0.27), w, h, b * k, phase);
          p.line(x + w * a / b, Y(0.27), x + w * a / b, Y(0.80), { color: C.yellow, dash: [5, 4], width: 1.5 });
          label((a * k) + '/' + (b * k) + ' = ' + a + '/' + b, X(0.5), Y(0.17), C.yellow);
        }
        label('The whole and the shaded length stay fixed.', X(0.5), Y(0.07));
      } else if (s.mode === 'product') {
        const side = Math.min(W * 0.76, H * 0.65), x = X(0.5) - side / 2, y = Y(0.49) - side / 2;
        p.rect(x, y, side * a / b, side, { fill: C.teal, fillAlpha: 0.25, width: 0 });
        const rowHeight = side * c / d * phase;
        if (rowHeight > 0) {
          p.rect(x, y + side - rowHeight, side, rowHeight, { fill: C.orange, fillAlpha: 0.18, width: 0 });
          p.rect(x, y + side - rowHeight, side * a / b, rowHeight, { fill: C.yellow, fillAlpha: 0.6, width: 0 });
        }
        p.rect(x, y, side, side, { color: C.blue, width: 1.5 }); cuts(x, y, side, side, b);
        for (let j = 1; j < d; j++) p.line(x, y + side * j / d, x + side, y + side * j / d, { color: C.dim, alpha: phase, width: 1 });
        label(a + '/' + b + ' of the width', X(0.5), Y(0.88), C.teal);
        label(c + '/' + d + ' of the height', X(0.5), Y(0.10), C.orange);
        label(phase === 1 ? c + '/' + d + ' × ' + a + '/' + b + ' = ' + (a * c) + '/' + (b * d) : 'The square is one whole.', X(0.5), Y(0.96), C.yellow);
      } else {
        const x = X(0.10), unit = W * 0.40, h = H * 0.10, recut = s.mode === 'raw' ? 0 : s.mode === 'common' ? phase : 1;
        bar(x, Y(0.72), unit, h, b, a / b, C.teal); bar(x, Y(0.45), unit, h, d, c / d, C.orange);
        cuts(x, Y(0.72), unit, h, common, recut); cuts(x, Y(0.45), unit, h, common, recut);
        label(a + '/' + b + (recut === 1 ? ' = ' + first + '/' + common : ''), X(0.64), Y(0.77), C.teal);
        label(c + '/' + d + (recut === 1 ? ' = ' + second + '/' + common : ''), X(0.64), Y(0.50), C.orange);
        if (s.mode === 'add') {
          // Move both coloured amounts from the input rows to a common output row.
          const y1 = MathX.lerp(Y(0.72), Y(0.18), phase), y2 = MathX.lerp(Y(0.45), Y(0.18), phase);
          const x2 = MathX.lerp(x, x + unit * a / b, phase);
          p.rect(x, y1, unit * a / b, h, { color: C.teal, fill: C.teal, fillAlpha: 0.45, width: 1 });
          p.rect(x2, y2, unit * c / d, h, { color: C.orange, fill: C.orange, fillAlpha: 0.45, width: 1 });
          cuts(x, y1, unit * a / b, h, first); cuts(x2, y2, unit * c / d, h, second);
          const wholes = Math.max(1, Math.ceil(a / b + c / d));
          for (let i = 0; i < wholes; i++) p.rect(x + i * unit, Y(0.18), unit, h, { color: C.blue, width: 1 });
          const wrong = (a + c) / (b + d);
          p.line(x + unit * wrong, Y(0.15), x + unit * wrong, Y(0.31), { color: C.dim, dash: [4, 4], width: 1 });
          label('sum ' + (first + second) + '/' + common + '; wrong rule ' + (a + c) + '/' + (b + d), X(0.5), Y(0.07), C.yellow);
        } else if (s.mode === 'subtract') {
          const origin = X(0.5), result = a / b - c / d, length = unit * result;
          p.line(X(0.08), Y(0.18), X(0.92), Y(0.18), { color: C.dim, width: 1 });
          p.rect(Math.min(origin, origin + length), Y(0.18), Math.abs(length), h, { color: C.yellow, fill: C.yellow, fillAlpha: 0.4, width: 1 });
          cuts(Math.min(origin, origin + length), Y(0.18), Math.abs(length), h, Math.abs(first - second));
          if (result >= 0 && c > 0) {
            const ry = Y(0.18) - phase * H * 0.07;
            p.rect(origin + length, ry, unit * c / d, h, { color: C.orange, fill: C.orange, fillAlpha: (1 - phase) * 0.3, alpha: 1 - phase, width: 1 });
            cuts(origin + length, ry, unit * c / d, h * (1 - phase), second);
          }
          label('0', origin, Y(0.18), C.dim, 18);
          label(('difference ' + (first - second) + '/' + common).replace(/-/g, '−') + ' (negative extends left)', X(0.5), Y(0.06), C.yellow);
        } else label(recut === 1 ? 'Now the part sizes agree.' : 'Equal whole lengths; unequal part sizes.', X(0.5), Y(0.18));
        label('Each blue outline marks the same unit length.', X(0.5), Y(0.95), C.blue);
      }
    },
    readouts: [
      { label: 'first a/b; second c/d', value: s => { const v = numbers(s); return v.a + '/' + v.b + '; ' + v.c + '/' + v.d; } },
      { label: 'equivalent fraction ak/bk', value: s => { const v = numbers(s); return v.a * v.k + '/' + v.b * v.k; } },
      { label: 'common denominator', value: s => numbers(s).common, digits: 0 },
      { label: 'sum; difference', value: s => { const v = numbers(s); return fraction(v.first + v.second, v.common) + '; ' + fraction(v.first - v.second, v.common); } },
      { label: 'product ac/bd', value: s => { const v = numbers(s); return v.a * v.c + '/' + v.b * v.d + ' = ' + fraction(v.a * v.c, v.b * v.d); } }
    ],
    steps: [
      { title: 'Can the name change without the amount changing?', see: 'The blue outline is one whole; the teal length is 3 of its 4 equal parts. How could the same length be named in smaller parts? Keep the whole fixed.', say: 'three quarters counts three parts when four equal parts make the whole.', enter(api) { enter(api, 'equivalent', 3, 4, 1, 2, 2, 0); } },
      { title: 'Cut each part in half', see: 'The lower bar repeats the same teal length, then new cuts grow through it. Each quarter splits into 2, so the whole has 8 parts and the shading has 6. The yellow guide stays fixed: 3/4 = 6/8.', say: 'three quarters equals six eighths because the parts are half as large.', enter(api) { enter(api, 'equivalent', 3, 4, 1, 2, 2, 0, 1); } },
      { title: 'Unlike parts cannot be counted together', see: 'The teal bar shows 1/2 and the orange bar shows 1/3. Both use the same whole length, but a half and a third have different sizes. Their counts need a common unit before addition.', say: 'one half and one third use different part sizes.', enter(api) { enter(api, 'raw', 1, 2, 1, 3, 2, 0); } },
      { title: 'Recut both into sixths', see: 'New cuts grow through both bars without moving either coloured end. The teal amount becomes 3/6 and the orange amount becomes 2/6. Sixths are now a common unit.', say: 'one half is three sixths, and one third is two sixths.', enter(api) { enter(api, 'common', 1, 2, 1, 3, 2, 0, 1); } },
      { title: 'Slide the equal parts together', see: 'Copies of the teal and orange amounts slide end to end in the bottom row, giving 3/6 + 2/6 = 5/6. The dashed grey mark shows the wrong rule’s 2/5, which is smaller than 1/2 alone. Adding denominators did not add the amounts.', say: 'one half plus one third equals five sixths.', enter(api) { enter(api, 'add', 1, 2, 1, 3, 2, 0, 1); } },
      { title: 'Subtract with the same unit', see: 'The lesson’s 3/4 − 1/6 becomes 9/12 − 2/12. The orange amount leaves the bottom row, which keeps 7 yellow twelfths. Thus 3/4 − 1/6 = 7/12.', say: 'nine twelfths minus two twelfths equals seven twelfths.', enter(api) { enter(api, 'subtract', 3, 4, 1, 6, 2, 0, 1); } },
      { title: 'Start with three quarters of a square', see: 'The blue square is one whole and its 4 columns have equal width. The teal shading fills 3 columns, so it is 3/4 of the whole. Next take half of that shaded area.', say: 'the three shaded columns are three quarters of the whole square.', enter(api) { enter(api, 'product', 3, 4, 1, 2, 2, 0); } },
      { title: 'Take a fraction of a fraction', see: 'The orange band grows to the top half, cutting the square into 2 rows and 4 columns. Yellow marks the overlap: 3 of the 8 equal cells. The lesson’s product is (1/2) × (3/4) = 3/8; the numerators multiply and the denominators multiply.', say: 'one half of three quarters is three eighths.', enter(api) { enter(api, 'product', 3, 4, 1, 2, 2, 0, 1); } }
    ],
    controls: [
      { key: 'a', label: 'first numerator a (at most b)', min: 0, max: 6, step: 1, change: normalize },
      { key: 'b', label: 'first denominator b', min: 1, max: 6, step: 1, change: normalize },
      { key: 'c', label: 'second numerator c (at most d)', min: 0, max: 6, step: 1, change: normalize },
      { key: 'd', label: 'second denominator d', min: 1, max: 6, step: 1, change: normalize },
      { key: 'k', label: 'equal pieces per old part k', min: 1, max: 6, step: 1, change(api) { normalize(api); api.set({ mode: 'equivalent', phase: 1 }); } },
      { key: 'mode', label: 'picture for your fractions (from zero to one)', type: 'choice', options: [['equivalent', 'equivalent parts'], ['add', 'addition'], ['subtract', 'subtraction'], ['product', 'product']], change(api) { api.set({ phase: 1 }); } }
    ],
    predict: [
      { q: 'By hand: 3/4 becomes how many twenty-fourths?', answer: 18, tol: 0, digits: 0, explain: '24 ÷ 4 = 6 pieces per quarter. Multiply both counts by 6: 3/4 = 18/24.', reveal(api) { enter(api, 'equivalent', 3, 4, 1, 2, 6, 0, 1); } },
      { q: 'By hand: write 1/6 + 1/4 in twelfths. What is the numerator?', answer: 5, tol: 0, digits: 0, explain: '1/6 = 2/12 and 1/4 = 3/12. Add the counts: 2 + 3 = 5, giving 5/12.', reveal(api) { enter(api, 'add', 1, 6, 1, 4, 2, 0, 1); } }
    ]
  });
})();
