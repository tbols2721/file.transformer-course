/* Lesson 019: count paths, then identify the paths that describe the same outcome. */
(function () {
  'use strict';
  const C = Viz.colors, base = { mode: 'outfits', depth: 1, restricted: false, k: 2, group: 0, gather: 0, n: 3, b: 1, progress: 0, recurrence: false };
  const whole = (x, lo, hi) => MathX.clamp(Math.round(x), lo, hi);
  const choose = (n, k) => k < 0 || k > n ? 0 : MathX.factorial(n) / (MathX.factorial(k) * MathX.factorial(n - k));
  function selections(k, prefix = '') { return prefix.length === k ? [prefix] : Array.from('ABCDE').filter(c => !prefix.includes(c)).flatMap(c => selections(k, prefix + c)); }
  function groups(s) { const leaves = selections(whole(s.k, 1, 3)), keys = [...new Set(leaves.map(t => t.split('').sort().join('')))]; return { leaves, keys, selected: keys[whole(s.group, 0, keys.length - 1)] }; }
  function enter(api, values, target) { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 2400, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1 }, state: base,
    draw(p, s) {
      p.clear();
      const bounds = p.bounds(), X = t => MathX.lerp(bounds.xmin, bounds.xmax, t), Y = t => MathX.lerp(bounds.ymin, bounds.ymax, t);
      const dot = (x, y, o) => p.dot(X(x), Y(y), o), text = (t, x, y, o) => p.text(t, X(x), Y(y), o);
      const edge = (x, y, u, v, o) => p.line(X(x), Y(y), X(u), Y(v), o);
      if (s.mode === 'outfits') {
        dot(0.5, 0.90, { color: C.blue });
        text('start', 0.5, 0.90, { dy: -18, align: 'center', color: C.dim });
        ['red shirt', 'blue shirt', 'green shirt'].forEach((name, i) => {
          const x = 0.18 + 0.32 * i, t = MathX.clamp(s.depth - 1, 0, 1);
          edge(0.5, 0.90, x, 0.56, { color: C.blue }); dot(x, 0.56, { color: C.blue });
          text(name, x, 0.56, { dy: -18, align: 'center', color: C.blue });
          if (t > 0) [0, 1].forEach(h => {
            const missing = s.restricted && i === 1 && h === 1, u = x + (h ? 0.09 : -0.09), v = MathX.lerp(0.56, 0.14, t);
            edge(x, 0.56, MathX.lerp(x, u, t), v, { color: missing ? C.dim : C.orange, dash: missing ? [3, 5] : [], alpha: missing ? 0.35 : 1 });
            if (!missing) dot(MathX.lerp(x, u, t), v, { color: C.yellow, r: 5 });
          });
        });
        if (s.depth > 1) text('Under each shirt: cap left, beanie right', 0.5, 0.055, { color: C.orange, align: 'center', size: 13 });
      } else if (s.mode === 'select') {
        // Every table index and count is rounded and clamped here, including intermediate animation values.
        const k = whole(s.k, 1, 3), { leaves, keys, selected } = groups(s), last = leaves.length - 1;
        const at = prefix => { const ids = leaves.map((t, i) => t.startsWith(prefix) ? i : -1).filter(i => i >= 0); return 0.07 + 0.86 * (ids[0] + ids[ids.length - 1]) / (2 * last); };
        dot(0.5, 0.91, { color: C.blue });
        for (let d = 1; d <= k; d++) {
          const visible = MathX.clamp(s.depth - d + 1, 0, 1);
          if (!visible) continue;
          [...new Set(leaves.map(t => t.slice(0, d)))].forEach(prefix => {
            const parent = prefix.slice(0, -1), x = at(prefix), y = 0.91 - 0.65 * d / k, px = parent ? at(parent) : 0.5, py = 0.91 - 0.65 * (d - 1) / k;
            const chosen = d === k && prefix.split('').sort().join('') === selected && s.gather > 0;
            edge(px, py, MathX.lerp(px, x, visible), MathX.lerp(py, y, visible), { color: C.blue, width: k === 3 ? 0.7 : 1.2, alpha: 0.6 });
            dot(x, y, { color: chosen ? C.yellow : C.blue, r: k === 3 ? 2 : 4, alpha: visible });
            if (d === 1 && !s.gather) text(prefix, x, y, { color: C.blue, dy: -16, align: 'center' });
          });
        }
        if (s.gather > 0) {
          leaves.forEach((word, i) => {
            const key = word.split('').sort().join(''), index = keys.indexOf(key), rank = leaves.filter(t => t.split('').sort().join('') === key).indexOf(word);
            const gx = 0.07 + 0.86 * (index + 0.5) / keys.length, gy = 0.055 + 0.02 * rank;
            const x = 0.07 + 0.86 * i / last, chosen = key === selected;
            edge(x, 0.26, MathX.lerp(x, gx, s.gather), MathX.lerp(0.26, gy, s.gather), { color: chosen ? C.yellow : C.dim, alpha: chosen ? 0.8 : 0.18, width: 0.7 });
            dot(MathX.lerp(x, gx, s.gather), MathX.lerp(0.26, gy, s.gather), { color: chosen ? C.yellow : C.blue, r: k === 3 ? 2 : 3 });
          });
          text('Yellow group: {' + selected.split('').join(', ') + '}', 0.07, 0.96, { color: C.yellow, size: 13 });
          text('Each stack is one subset', 0.93, 0.96, { color: C.dim, align: 'right', size: 13 });
        }
      } else {
        const n = whole(s.n, 0, 6), k = whole(s.b, 0, n), span = Math.max(1, n), t = MathX.clamp(s.progress, 0, n);
        const gx = i => 0.12 + 0.76 * i / span, gy = j => 0.14 + 0.70 * j / span;
        text('right: choose a', 0.93, 0.055, { color: C.teal, align: 'right', size: 13 });
        text('up: choose b', 0.07, 0.95, { color: C.orange, size: 13 });
        for (let d = 0; d <= n; d++) for (let j = 0; j <= d; j++) {
          const i = d - j, alpha = MathX.clamp(t - d + 1, 0, 1);
          if (!alpha) continue;
          if (d) {
            if (i) edge(gx(i - 1), gy(j), gx(i), gy(j), { color: C.teal, alpha, width: 1.5 });
            if (j) edge(gx(i), gy(j - 1), gx(i), gy(j), { color: C.orange, alpha, width: 1.5 });
          }
          dot(gx(i), gy(j), { color: d === n ? C.yellow : C.dim, r: 4, alpha });
          if (d === n && !s.recurrence) text(String(choose(n, j)), gx(i), gy(j), { color: C.yellow, dx: 10, dy: -13, alpha });
        }
        if (s.recurrence && t >= n) {
          const i = n - k, j = k;
          [[i - 1, j, C.teal], [i, j - 1, C.orange]].filter(q => q[0] >= 0 && q[1] >= 0).forEach(([u, v, color]) => {
            p.arrow(X(gx(u)), Y(gy(v)), X(gx(i)), Y(gy(j)), { color, width: 4 });
            text(String(choose(n - 1, v)), gx(u), gy(v), { color, dx: 10, dy: -16 });
          });
          dot(gx(i), gy(j), { color: C.yellow, ring: true, r: 8 });
          text(String(choose(n, k)), gx(i), gy(j), { color: C.yellow, dx: 10, dy: -16 });
        }
      }
    },
    readouts: [
      { label: 'outfit leaves (complete choices)', value: s => s.mode === 'outfits' ? (s.depth < 2 ? 'hat choices not yet complete' : s.restricted ? '2 + 1 + 2 = 5' : '3 × 2 = 6') : '—' },
      { label: 'ordered selections P(5,k)', value: s => s.mode === 'select' ? groups(s).leaves.length : '—', digits: 0 },
      { label: 'orders per subset k!', value: s => s.mode === 'select' ? MathX.factorial(whole(s.k, 1, 3)) : '—', digits: 0 },
      { label: 'subsets C(5,k)', value: s => s.mode === 'select' ? groups(s).keys.length : '—', digits: 0 },
      { label: 'yellow subset orders', value: s => s.mode === 'select' && s.gather ? groups(s).leaves.filter(t => t.split('').sort().join('') === groups(s).selected).join(', ') : '—' },
      { label: 'frontier: C(n,0) … C(n,n)', value: s => s.mode === 'grid' ? Array.from({ length: whole(s.n, 0, 6) + 1 }, (_, k) => choose(whole(s.n, 0, 6), k)).join(', ') : '—' },
      { label: 'all factor-choice paths 2ⁿ', value: s => s.mode === 'grid' ? 2 ** whole(s.n, 0, 6) : '—', digits: 0 },
      { label: 'ringed endpoint coefficient', value: s => { const n = whole(s.n, 0, 6), k = whole(s.b, 0, n); return s.mode === 'grid' && s.recurrence ? 'C(' + n + ',' + k + ') = ' + choose(n, k) : '—'; } }
    ],
    steps: [
      { title: 'Name an outcome before counting it', see: 'The blue tree chooses a red, blue or green shirt; the words name the shirt colours, while blue ink means a first choice. An outfit needs a shirt and a hat. How many complete paths will there be after the hat choices appear?', say: 'one outcome is one shirt together with one hat.', enter(api) { enter(api, {}); } },
      { title: 'Equal branches give a product', see: 'Each blue shirt branch now splits into orange hat branches: cap on the left and beanie on the right. The yellow leaves count complete outfits: 3 × 2 = 6. Multiply because every shirt has the same number of hats.', say: 'three choices, each followed by two choices, give six outcomes.', enter(api) { enter(api, {}, { depth: 2 }); } },
      { title: 'Unequal branches need a sum', see: 'The blue shirt may now go only with the cap. Its missing beanie branch is grey and has no yellow leaf. The count is 2 + 1 + 2 = 5, so the old product no longer applies.', say: 'add the branch counts when they are unequal.', enter(api) { enter(api, { depth: 2, restricted: true }); } },
      { title: 'Choose distinct people in order', see: 'The blue tree now chooses a chair, then a secretary, from A, B, C, D, E. No person can repeat, so the branching falls from 5 to 4 and ends in 20 leaves. Each path names an ordered pair.', say: 'five choices for chair and four for secretary give twenty ordered pairs.', enter(api) { enter(api, { mode: 'select', depth: 1 }, { depth: 2 }); } },
      { title: 'Collect orders that name the same subset', see: 'Copies of the leaves move into stacks, one stack per subset; yellow selects the stack for A and B and the matching tree leaves. AB and BA are the same committee, so each stack has 2! = 2 orders and C(5,2) = 20/2 = 10. Use k to try larger selections and the group slider to inspect another stack.', say: 'n choose k is the ordered count divided by k factorial, for distinct items without reuse.', enter(api) { enter(api, { mode: 'select', depth: 2 }, { gather: 1 }); } },
      { title: 'Choose a or b from each factor', see: 'A teal step right chooses a; an orange step up chooses b. For (a + b)² the yellow endpoint counts are 1, 2, 1: ab and ba reach the same middle point. Paths that merge still count separately.', say: 'a squared plus two a b plus b squared counts the choices from two factors.', enter(api) { enter(api, { mode: 'grid', n: 2 }, { progress: 2 }); } },
      { title: 'Add a third factor', see: 'The grid grows to the choices for (a + b)³. Its yellow frontier counts are 1, 3, 3, 1, whose sum is 8 paths. The endpoint with k upward steps contributes C(n,k) to the coefficient of aⁿ⁻ᵏbᵏ.', say: 'three factors give a cubed, plus three a squared b, plus three a b squared, plus b cubed.', enter(api) { enter(api, { mode: 'grid', n: 3, progress: 2 }, { progress: 3 }); } },
      { title: 'Each last step supplies a recurrence', see: 'At the yellow endpoint for a²b, the thick teal arrow brings 2 paths and the thick orange arrow brings 1. Thus C(3,1) = 2 + 1 = 3: C(n,k) = C(n−1,k) + C(n−1,k−1). An absent predecessor contributes zero; the empty path has count one.', say: 'count the paths arriving from the left, then add the paths arriving from below.', enter(api) { enter(api, { mode: 'grid', n: 3, progress: 3, recurrence: true }); } }
    ],
    controls: [
      { key: 'k', label: 'distinct selections k from five', min: 1, max: 3, step: 1, change(api) { api.set({ mode: 'select', depth: 3, gather: 1 }); } },
      { key: 'group', label: 'subset stack (clamped to existing stacks)', min: 0, max: 9, step: 1, change(api) { api.set({ mode: 'select', depth: 3, gather: 1 }); } },
      { key: 'n', label: 'number of factors n', min: 0, max: 6, step: 1, change(api) { api.set({ mode: 'grid', progress: 6 }); } },
      { key: 'b', label: 'upward steps k at highlighted endpoint', min: 0, max: 6, step: 1, change(api) { api.set({ mode: 'grid', progress: 6, recurrence: true }); } }
    ],
    predict: [
      { q: 'Choose a committee of 3 from 5 distinct people without reuse. How many subsets?', answer: 10, tol: 0.005, digits: 0, explain: 'P(5,3) = 5 × 4 × 3 = 60; 3! = 6, so C(5,3) = 60/6 = 10.', reveal(api) { enter(api, { mode: 'select', k: 3, depth: 3, gather: 1 }); } },
      { q: 'In (a + b)³, what is the coefficient of a²b?', answer: 3, tol: 0.005, digits: 0, explain: 'Choose the one factor supplying b: C(3,1) = 3. The paths aab, aba and baa all give a²b.', reveal(api) { api.goto(7); } }
    ]
  });
})();
