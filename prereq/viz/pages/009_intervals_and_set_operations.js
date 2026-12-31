/* Lesson 009: exact endpoint decisions drive both the stretches and their notation. */
(function () {
  'use strict';
  const C = Viz.colors, num = x => String(Number(x.toFixed(1))).replace('-', '−');
  const initial = { mode: 'intervals', a: 2, b: 5, c: 2, d: 5, ac: true, bc: true, cc: false, dc: false, x: 3.7, rows: 0, merge: 0, drag: '' };
  const names = ['A ∪ B', 'A ∩ B', 'A \\ B', 'ℝ \\ A'];
  const inside = (x, l, r, lc, rc) => (x > l || (lc && x === l)) && (x < r || (rc && x === r));
  function member(s, op, x) {
    const a = inside(x, s.a, s.b, s.ac, s.bc), b = inside(x, s.c, s.d, s.cc, s.dc);
    return [a, b, a || b, a && b, a && !b, !a][op];
  }
  // Split at every endpoint; test each open stretch and each endpoint separately, then merge connected pieces.
  function pieces(s, op) {
    const ends = [-Infinity, ...Array.from(new Set([s.a, s.b, s.c, s.d])).sort((a, b) => a - b), Infinity], atoms = [];
    for (let i = 0; i < ends.length - 1; i++) {
      const l = ends[i], r = ends[i + 1], x = !isFinite(l) ? r - 1 : !isFinite(r) ? l + 1 : (l + r) / 2;
      if (member(s, op, x)) atoms.push([l, r, false, false]);
      if (isFinite(r) && member(s, op, r)) atoms.push([r, r, true, true]);
    }
    const out = [];
    atoms.forEach(a => { const last = out[out.length - 1]; if (last && last[1] === a[0] && (last[3] || a[2])) { last[1] = a[1]; last[3] = a[3]; } else out.push(a.slice()); });
    return out;
  }
  const notation = parts => parts.length ? parts.map(([l, r, lc, rc]) => l === r ? '{' + num(l) + '}' : (lc ? '[' : '(') + (isFinite(l) ? num(l) : '−∞') + ', ' + (isFinite(r) ? num(r) : '∞') + (rc ? ']' : ')')).join(' ∪ ') : '∅';
  const result = (s, op) => notation(pieces(s, op));
  function start(api, values) { api.set(Object.assign({}, initial, values)); }
  function adjust(api, key) {
    const s = api.state, limits = { a: [-3, s.b], b: [s.a, 6], c: [-3, s.d], d: [s.c, 6], x: [-4, 7] };
    api.set({ [key]: MathX.clamp(Math.round(s[key] * 10) / 10, ...limits[key]), mode: 'intervals' });
  }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 12 }, state: initial,
    draw(p, s) {
      p.clear(); const b = p.bounds(), X = t => MathX.lerp(b.xmin, b.xmax, t), Y = t => MathX.lerp(b.ymin, b.ymax, t);
      const text = (v, x, y, color = C.text) => p.text(v, X(x), Y(y), { color, align: 'center', size: 15 });
      if (s.mode === 'finite') {
        const t = MathX.clamp(s.merge, 0, 1), rect = (x, y, w, h, color) => p.rect(X(x), Y(y), X(x + w) - X(x), Y(y + h) - Y(y), { color, fill: color, fillAlpha: 0.08 });
        rect(0.06, 0.08, 0.88, 0.83, C.dim); rect(0.13, 0.31, 0.48, 0.48, C.teal); rect(0.39, 0.31, 0.48, 0.48, C.orange);
        text('A', 0.24, 0.84, C.teal); text('B', 0.76, 0.84, C.orange);
        text('1', 0.25, 0.55, C.teal); text('3', 0.75, 0.55, C.orange); text('5', 0.88, 0.18, C.dim);
        for (const [v, y] of [[2, 0.65], [4, 0.44]]) {
          text(String(v), 0.46 + 0.04 * t, y, t === 1 ? C.yellow : C.teal);
          if (t < 1) p.text(String(v), X(0.54 - 0.04 * t), Y(y), { color: C.orange, align: 'center', alpha: 1 - t, size: 15 });
        }
        text(t === 1 ? '|A ∪ B| = 3 + 3 − 2 = 4' : '|A| + |B| = 3 + 3 = 6 counts', 0.5, 0.24, C.yellow);
        return;
      }
      const at = x => X(0.1 + (x + 4) / 11 * 0.8), count = MathX.clamp(Math.round(s.rows), 0, 4);
      const end = (x, y, closed, color) => { p.dot(x, y, { r: 6, color: C.bg }); p.dot(x, y, { r: 6, color, ring: !closed }); };
      const drawRow = (op, i) => {
        const yy = 0.82 - i * 0.135, y = Y(yy), color = op === 0 ? C.teal : op === 1 ? C.orange : C.yellow;
        p.line(at(-4), y, at(7), y, { color: C.grid, width: 1 });
        for (let x = -4; x <= 7; x++) p.line(at(x), Y(yy - 0.008), at(x), Y(yy + 0.008), { color: C.dim, width: 1 });
        const parts = pieces(s, op);
        parts.forEach(([l, r, lc, rc]) => {
          const lo = Math.max(-4, l), hi = Math.min(7, r); if (lo > hi) return;
          p.line(at(lo), y, at(hi), y, { color, width: 5 });
          if (isFinite(l)) end(at(l), y, lc, color); else p.arrow(at(-3.6), y, at(-4), y, { color });
          if (isFinite(r)) end(at(r), y, rc, color); else p.arrow(at(6.6), y, at(7), y, { color });
        });
        p.text((op < 2 ? ['A', 'B'][op] : names[op - 2]) + ' = ' + notation(parts), X(0.1), Y(yy), { color, dy: -20, size: 14 });
        p.dot(at(s.x), y, { color: C.yellow, r: 3, ring: !member(s, op, s.x) });
      };
      p.line(at(s.x), Y(0.11), at(s.x), Y(0.91), { color: C.yellow, width: 1, dash: [3, 4] });
      for (let op = 0; op < 2 + count; op++) drawRow(op, op);
      text('test x = ' + num(s.x), 0.5, 0.96, C.yellow);
      text('drag the ends; filled includes, hollow excludes', 0.5, 0.055, C.dim);
    },
    init(api) {
      api.plot.onDrag((x, y, phase) => {
        const s = api.state, p = api.plot; if (s.mode !== 'intervals') return;
        const b = p.bounds(), X = t => MathX.lerp(b.xmin, b.xmax, t), Y = t => MathX.lerp(b.ymin, b.ymax, t), at = v => X(0.1 + (v + 4) / 11 * 0.8);
        if (phase === 'down') {
          const handles = [['a', 0.82], ['b', 0.82], ['c', 0.685], ['d', 0.685], ['x', 0.91]];
          const nearest = handles.map(([k, yy]) => [k, Math.hypot(p.sx(x) - p.sx(at(s[k])), p.sy(y) - p.sy(Y(yy)))]).sort((a, b) => a[1] - b[1])[0];
          api.set({ drag: nearest[1] < 24 ? nearest[0] : '' });
        }
        if (s.drag) { const key = s.drag; api.set({ [key]: ((x - X(0.1)) / (X(0.9) - X(0.1))) * 11 - 4 }); adjust(api, key); }
        if (phase === 'up') api.set({ drag: '' });
      });
    },
    readouts: [
      { label: 'A', value: s => s.mode === 'finite' ? '{1, 2, 4}' : result(s, 0) },
      { label: 'B', value: s => s.mode === 'finite' ? '{2, 3, 4}' : result(s, 1) },
      ...names.map((label, i) => ({ label: i === 3 ? 'complement of A' : label, value: s => s.mode === 'finite' ? ['{1, 2, 3, 4}', '{2, 4}', '{1}', '{3, 5}'][i] : 'x: ' + (member(s, i + 2, s.x) ? 'in' : 'out') })),
      { label: 'U / x', value: s => s.mode === 'finite' ? 'U = {1, 2, 3, 4, 5}' : 'x = ' + num(s.x) + '; U = ℝ' }
    ],
    steps: [
      { title: 'Which points belong?', see: 'Teal A = [2, 5] includes both endpoints; orange B = (2, 5) excludes them. Both stretches contain the yellow test point x = 3.7. What changes when the point reaches an end?', say: 'a bracket includes an end, and a parenthesis leaves it out.', enter(api) { start(api); } },
      { title: 'Test exactly at an end', see: 'The yellow test point moves from 3.7 to 2. At 2 it belongs to teal A but not orange B, even though the two stretches cover the same interior. The switches change inclusion at an end without moving it.', say: 'two belongs to the closed interval and not to the open interval.', enter(api) { start(api); api.animate({ x: 2 }, 1600, 'inOut'); } },
      { title: 'Union keeps either membership', see: 'Orange B changes to the lesson’s (−3, 3), while teal A stays [2, 5]. The yellow union row keeps every point in either: A ∪ B = (−3, 5]. Drag an end to separate the intervals and the union can have a gap.', say: 'union means in the first set or in the second or in both.', enter(api) { start(api, { rows: 1 }); api.animate({ c: -3, d: 3 }, 2000, 'inOut'); } },
      { title: 'Intersection keeps both memberships', see: 'The next yellow row keeps only the overlap of teal A = [2, 5] and orange B = (−3, 3). The result is A ∩ B = [2, 3): it includes 2 and excludes 3.', say: 'intersection requires both membership tests to pass.', enter(api) { start(api, { c: -3, d: 3, rows: 2, x: 2 }); } },
      { title: 'Difference removes B from A', see: 'The next yellow row starts with teal A and removes every member of orange B. Thus A \\ B = [3, 5]; the endpoint 3 stays because B excludes it. Difference depends on which set you start from.', say: 'A without B keeps the members of A that are not in B.', enter(api) { start(api, { c: -3, d: 3, rows: 3, x: 3 }); } },
      { title: 'Complement needs a universe', see: 'For these intervals the universe is ℝ, all real numbers. The bottom yellow row is ℝ \\ A = (−∞, 2) ∪ (5, ∞); arrows continue beyond the frame. The yellow test at 5 is outside this complement because teal A includes 5.', say: 'the complement keeps the members of the chosen universe that A leaves out.', enter(api) { start(api, { c: -3, d: 3, rows: 4, x: 5 }); } },
      { title: 'Now count the finite sets', see: 'The grey rectangle is U = {1, 2, 3, 4, 5}; teal A = {1, 2, 4} and orange B = {2, 3, 4} overlap. Two copies of each shared label show how adding the counts counts 2 and 4 twice; they are not extra members. The sum 3 + 3 = 6 is too large for the union.', say: 'adding the two counts counts each shared member twice.', enter(api) { start(api, { mode: 'finite' }); } },
      { title: 'Subtract one copy of the overlap', see: 'The duplicate labels merge into one yellow copy each in the overlap. Now |A ∪ B| = |A| + |B| − |A ∩ B| = 3 + 3 − 2 = 4. The finite union contains 1, 2, 3 and 4; an interval of positive length has infinitely many members.', say: 'add both counts, then subtract the overlap once.', enter(api) { start(api, { mode: 'finite' }); api.animate({ merge: 1 }, 2000, 'inOut'); } }
    ],
    controls: [
      ...[['a', 'A left end'], ['b', 'A right end'], ['c', 'B left end'], ['d', 'B right end']].map(([key, label]) => ({ key, label, min: -3, max: 6, step: 0.1, digits: 1, change(api) { adjust(api, key); } })),
      ...[['ac', 'A left closed'], ['bc', 'A right closed'], ['cc', 'B left closed'], ['dc', 'B right closed']].map(([key, label]) => ({ key, label, type: 'check', change(api) { api.set({ mode: 'intervals' }); } })),
      { key: 'x', label: 'test point x', min: -4, max: 7, step: 0.1, digits: 1, change(api) { adjust(api, 'x'); } },
      { type: 'button', label: 'show all four operations', click(api) { api.set({ mode: 'intervals', rows: 4 }); } }
    ],
    predict: [
      { q: 'For A = [2, 5] and B = (−3, 3), how many of the endpoints 2, 3 belong to A ∩ B?', answer: 1, tol: 0.001, digits: 0, explain: '2 passes both tests; 3 fails B’s strict upper bound. Exactly one of the two endpoints belongs.', reveal(api) { api.goto(3); } },
      { q: 'For the finite sets A = {1, 2, 4} and B = {2, 3, 4}, what is |A ∪ B|?', answer: 4, tol: 0.001, digits: 0, explain: 'Each set has three members and the overlap has two: 3 + 3 − 2 = 4.', reveal(api) { api.goto(7); } }
    ]
  });
})();
