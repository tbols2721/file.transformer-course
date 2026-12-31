/* Base-ten trades conserve the number of unit squares. */
(function () {
  'use strict';
  const C = Viz.colors, clamp = MathX.clamp, mix = MathX.lerp;
  const integer = (x, max) => clamp(Math.round(x), 0, max);
  const digits = n => [Math.floor(n / 100), Math.floor(n / 10) % 10, n % 10];
  const values = s => { const a = integer(s.a, 449), b = integer(s.b, 549), A = digits(a), B = digits(b); return { a, b, A, B, h: A[0] + B[0], t: A[1] + B[1], o: A[2] + B[2] }; };
  function enter(api, mode, a, b, t, r, target) {
    api.set({ mode, a, b, t, r }); if (target) api.animate(target, 3000, 'inOut');
  }
  function trySum(api) { api.set({ mode: 'add', t: 0, r: 0 }); }
  Viz.page({
    view: { xmin: 0, xmax: 100, ymin: 0, ymax: 60, equal: true, margin: 0 },
    state: { mode: 'place', a: 347, b: 0, t: 0, r: 0 },
    draw(p, s) {
      const v = p.bounds(), W = v.xmax - v.xmin, H = v.ymax - v.ymin;
      const X = f => v.xmin + f * W, Y = f => v.ymin + f * H;
      const u = Math.min(W / 82, H / 50), base = Y(0.19), { a, b, A, h, t, o } = values(s);
      const pos = (kind, i) => kind === 100 ? [X(0.06) + i % 3 * 11 * u, base + Math.floor(i / 3) * 11 * u]
        : kind === 10 ? [X(0.55) + i % 10 * 1.35 * u, base + Math.floor(i / 10) * 12 * u]
          : [X(0.83) + Math.floor(i / 10) * 2 * u, base + i % 10 * 1.25 * u];
      const block = (kind, x, y, color, alpha = 1) => {
        const w = kind === 100 ? 10 * u : u, ht = kind === 1 ? u : 10 * u;
        p.rect(x, y, w, ht, { color, fill: color, fillAlpha: 0.20 * alpha, alpha, width: 0.7 });
        if (kind > 1) for (let k = 1; k < 10; k++) {
          p.line(x, y + k * u, x + w, y + k * u, { color, alpha: alpha * 0.55, width: 0.4 });
          if (kind === 100) p.line(x + k * u, y, x + k * u, y + ht, { color, alpha: alpha * 0.55, width: 0.4 });
        }
      };
      const at = (kind, i, color = C.blue, alpha = 1) => block(kind, ...pos(kind, i), color, alpha);
      const move = (kind, from, to, f) => block(kind, mix(from[0], to[0], f), mix(from[1], to[1], f), C.orange);
      p.clear();
      [[0.24, 'hundreds'], [0.63, 'tens'], [0.86, 'ones']].forEach(([x, name]) => p.text(name, X(x), Y(0.87), { align: 'center', color: C.dim }));
      [0.50, 0.78].forEach(x => p.line(X(x), Y(0.17), X(x), Y(0.82), { color: C.grid, width: 1 }));
      let caption = '', equation = '';
      if (s.mode === 'place') {
        [100, 10, 1].forEach((kind, k) => { for (let i = 0; i < A[k]; i++) at(kind, i); });
        equation = a + ' = ' + A[0] + ' × 100 + ' + A[1] + ' × 10 + ' + A[2];
        caption = 'A digit counts blocks of the named size.';
      } else if (s.mode === 'add') {
        const c1 = o >= 10 ? 1 : 0, c2 = t + c1 >= 10 ? 1 : 0;
        const f = clamp(s.t, 0, 1), g = clamp(s.t - 1, 0, 1), after = f >= 1;
        for (let i = 0; i < h; i++) at(100, i);
        for (let i = c1 ? 10 : 0; i < o; i++) at(1, i);
        if (!after) {
          for (let i = 0; i < t; i++) at(10, i);
          if (c1) { const to = pos(10, t); for (let i = 0; i < 10; i++) move(1, pos(1, i), [to[0], to[1] + i * u], f); }
        } else {
          for (let i = c2 ? 10 : 0; i < t + c1; i++) at(10, i);
          if (c2) { const to = pos(100, h); for (let i = 0; i < 10; i++) move(10, pos(10, i), [to[0] + i * u, to[1]], g); }
        }
        equation = a + ' + ' + b + ' = ' + (a + b);
        caption = s.t < 1 && c1 ? 'Trade ten ones for one ten.' : s.t < 2 && c2 ? 'Trade ten tens for one hundred.' : 'The trades keep the total fixed.';
        if (!c1 && !c2) caption = 'Every column holds fewer than ten: no carry.';
      } else {
        // The guided subtraction is fixed; sliders explicitly switch back to addition.
        const f = clamp(s.t, 0, 1), r = clamp(s.r, 0, 1), to = pos(10, 4);
        for (let i = 0; i < 4; i++) at(10, i, C.blue, i < 2 ? 1 - 0.85 * r : 1);
        for (let i = 0; i < 2; i++) at(1, i, C.blue, 1 - 0.85 * r);
        for (let i = 0; i < 10; i++) {
          const end = pos(1, i + 2), alpha = i < 6 ? 1 - 0.85 * r : 1;
          block(1, mix(to[0], end[0], f), mix(to[1] + i * u, end[1], f), C.orange, alpha);
        }
        if (r > 0) [10, 1].forEach(kind => { for (let i = 0; i < (kind === 10 ? 2 : 8); i++) {
          const q = pos(kind, i); p.line(q[0], q[1], q[0] + u, q[1] + (kind === 10 ? 10 : 1) * u, { color: C.dim, alpha: r, width: 2 });
        } });
        equation = r > 0 ? '52 − 28 = 24' : f === 1 ? '52 = 4 × 10 + 12' : '52 = 5 × 10 + 2';
        caption = r > 0 ? 'Cross out two tens and eight ones.' : 'Open one ten without changing the amount.';
      }
      p.text(equation, X(0.5), Y(0.96), { align: 'center', color: C.yellow, size: 18 });
      p.text(caption, X(0.5), Y(0.08), { align: 'center', color: C.dim, size: 13 });
    },
    readouts: [
      { label: 'calculation', value: s => s.mode === 'sub' ? '52 − 28 = 24' : s.mode === 'place' ? String(values(s).a) : values(s).a + ' + ' + values(s).b + ' = ' + (values(s).a + values(s).b) },
      { label: 'ones before a trade', value: s => s.mode === 'sub' ? 2 : values(s).o, digits: 0 },
      { label: 'carries (ones, tens)', value: s => { const v = values(s), c = v.o >= 10 ? 1 : 0; return s.mode === 'add' ? c + ', ' + (v.t + c >= 10 ? 1 : 0) : '—'; } }
    ],
    steps: [
      { title: 'What does a digit count?', see: 'How can the blue blocks name 347? A flat contains 100 unit squares, a rod contains 10, and a single square is one. Count 3 flats, 4 rods and 7 singles under their place names.', say: 'three hundred forty-seven is three hundreds, four tens and seven ones.', enter(api) { enter(api, 'place', 347, 0, 0, 0); } },
      { title: 'Add counts of the same unit', see: 'Combine the blocks of 28 and 17: 3 blue rods and 15 singles. The first ten singles are orange because they will move. Fifteen cannot be written as a single ones digit.', say: 'eight ones plus seven ones is fifteen ones.', enter(api) { enter(api, 'add', 28, 17, 0, 0); } },
      { title: 'Watch the carry move left', see: 'The ten orange squares close into a rod and move to the tens column. The total stays 45: 4 rods and 5 singles. The carry is a trade inside the amount.', say: 'ten ones become one ten, so twenty-eight plus seventeen equals forty-five.', enter(api) { enter(api, 'add', 28, 17, 0, 0, { t: 1 }); } },
      { title: 'Carry in two columns', see: 'For 276 + 548, the ones total is 14. Its carry makes 12 tens, so ten orange rods join into a hundred flat. The final counts are 8 hundreds, 2 tens and 4 ones: 824.', say: 'fourteen ones give a carried ten, and twelve tens give a carried hundred.', enter(api) { enter(api, 'add', 276, 548, 0, 0, { t: 2 }); } },
      { title: 'One carry can cause the next', see: 'For 99 + 1, the ones make 10 and send a rod left. That rod joins 9 tens, making 10 tens and then 1 hundred. Try other sums with the sliders, then press Trade the sum.', say: 'ninety-nine plus one equals one hundred.', enter(api) { enter(api, 'add', 99, 1, 0, 0, { t: 2 }); } },
      { title: 'Subtraction needs enough ones', see: 'Start the lesson’s 52 − 28 with 5 rods and 2 singles. The orange rod is the one to open next. Two singles cannot supply the 8 ones to remove.', say: 'fifty-two has enough in total, but its ones column needs regrouping.', enter(api) { enter(api, 'sub', 52, 28, 0, 0); } },
      { title: 'Open a rod into singles', see: 'One orange rod opens into 10 singles and moves right. Now 52 is 4 tens and 12 ones. Regrouping changes the blocks, while the amount stays fixed.', say: 'five tens and two ones equals four tens and twelve ones.', enter(api) { enter(api, 'sub', 52, 28, 0, 0, { t: 1 }); } },
      { title: 'Remove, then count what remains', see: 'The grey crosses remove 2 rods and 8 singles. The uncrossed blocks are 2 tens and 4 ones, so 52 − 28 = 24. Adding 28 back gives 52.', say: 'fifty-two minus twenty-eight equals twenty-four.', enter(api) { enter(api, 'sub', 52, 28, 1, 0, { r: 1 }); } }
    ],
    controls: [
      { key: 'a', label: 'first number (try a sum)', min: 0, max: 449, step: 1, change: trySum },
      { key: 'b', label: 'second number (try a sum)', min: 0, max: 549, step: 1, change: trySum },
      { type: 'button', label: 'Trade the sum', click(api) { trySum(api); api.animate({ t: 2 }, 3000, 'inOut'); } }
    ],
    predict: [
      { q: 'By hand: what is 21 + 13, a sum with no carry?', answer: 34, tol: 0, digits: 0, explain: 'Ones: 1 + 3 = 4. Tens: 2 + 1 = 3, so the sum is 34.', reveal(api) { enter(api, 'add', 21, 13, 0, 0, { t: 2 }); } },
      { q: 'By hand: what is 84 + 17 after both carries?', answer: 101, tol: 0, digits: 0, explain: '4 + 7 = 11 ones: carry 1 ten. Then 8 + 1 + 1 = 10 tens: carry 1 hundred, giving 101.', reveal(api) { enter(api, 'add', 84, 17, 0, 0, { t: 2 }); } }
    ]
  });
})();
