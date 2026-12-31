/* Lesson 012: retain A while replacing B; distinguish uniqueness from sensitivity. */
(function () {
  'use strict';
  const C = Viz.colors, base = { mode: 'original', second: false, m: 0, gap: 1, delta: 0, scaled: false };
  const fmt = (x, d = 3) => Viz.fmt(x, d).replace(/-/g, '−');
  function system(s) {
    if (s.mode === 'sensitive') return [[1, 1, 2], [1, 1.001, 2.001 + s.delta]];
    if (s.mode === 'parallel') return [[1, 1, 3], [2, 2, 7]];
    if (s.mode === 'family') return [[1, 1, 3], [2 - s.gap, 2 - 3 * s.gap, 6 - 5 * s.gap]];
    return [[1, 1, 7], [2 + s.m, 1 + s.m, 11 + 7 * s.m]];
  }
  const det = s => { const [a, b] = system(s); return MathX.mat2.det([a.slice(0, 2), b.slice(0, 2)]) * (s.scaled ? 1e6 : 1); };
  function solution(s) {
    if (s.mode === 'parallel' || (s.mode === 'family' && s.gap === 0)) return null;
    if (s.mode === 'sensitive') return [1 - s.delta / 0.001, 1 + s.delta / 0.001];
    return s.mode === 'family' ? [2, 1] : [4, 3];
  }
  const equation = (v, k) => fmt(k * v[0]) + 'x + ' + fmt(k * v[1]) + 'y = ' + fmt(k * v[2]);
  function enter(api, values, target) { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 2600, 'inOut'); }
  // Clip ax + by = r against the current visible rectangle, including vertical lines.
  function line(p, v, box, style) {
    const [a, b, r] = v, pts = [];
    const add = (x, y) => { if (x >= box.xmin - 1e-9 && x <= box.xmax + 1e-9 && y >= box.ymin - 1e-9 && y <= box.ymax + 1e-9 && !pts.some(q => Math.hypot(q[0] - x, q[1] - y) < 1e-8)) pts.push([x, y]); };
    if (Math.abs(b) > 1e-12) [box.xmin, box.xmax].forEach(x => add(x, (r - a * x) / b));
    if (Math.abs(a) > 1e-12) [box.ymin, box.ymax].forEach(y => add((r - b * y) / a, y));
    if (pts.length >= 2) p.line(...pts[0], ...pts[1], style);
  }
  Viz.page({
    view: { xmin: -1, xmax: 8, ymin: -1, ymax: 8, equal: true }, state: base,
    draw(p, s) {
      p.clear().grid({ step: 1 }).axes({ step: 2, xlabel: 'x', ylabel: 'y' });
      const b = p.bounds(), X = t => MathX.lerp(b.xmin, b.xmax, t), Y = t => MathX.lerp(b.ymin, b.ymax, t);
      const box = { xmin: X(0.06), xmax: X(0.94), ymin: Y(0.10), ymax: Y(0.80) }, [a, v] = system(s), k = s.scaled ? 1000 : 1;
      line(p, a, box, { color: C.blue, width: 4 });
      p.text('A: ' + equation(a, k), X(0.07), Y(0.94), { color: C.blue });
      if (!s.second) return;
      if (s.mode === 'original' && s.m !== 0) line(p, [2, 1, 11], box, { color: C.dim, width: 1, dash: [3, 5] });
      line(p, v, box, { color: C.orange, width: 2, dash: [9, 7] });
      p.text('B: ' + equation(v, k), X(0.07), Y(0.88), { color: C.orange });
      const q = solution(s);
      if (s.mode === 'sensitive') {
        p.dot(1, 1, { color: C.dim, ring: true, r: 9 });
        p.line(1, 1, q[0], q[1], { color: C.yellow, width: 3 });
      }
      if (q) {
        p.dot(q[0], q[1], { color: C.yellow, r: 6 });
        p.text('(' + fmt(q[0]) + ', ' + fmt(q[1]) + ')', q[0], q[1], { color: C.yellow, dx: 14, dy: -18 });
      } else if (s.mode === 'family') {
        [0, 1, 2, 3].forEach(x => p.dot(x, 3 - x, { color: C.yellow, r: 5 }));
      }
      const note = s.mode === 'parallel' ? 'B − 2A: 0 = 1; no shared point' : s.mode === 'family' && !q ? 'B − 2A: 0 = 0; all (t, 3 − t)' : s.mode === 'sensitive' ? 'True coordinates; the lines nearly overlap.' : 'A stays fixed; B + mA keeps the crossing.';
      p.text(note, X(0.5), Y(0.045), { color: C.dim, align: 'center', size: 13 });
    },
    readouts: [
      { label: 'D = ad − bc (equations as displayed)', value: s => s.second ? det(s) : 'add B first', digits: 3 },
      { label: 'solution (x, y)', value: s => !s.second ? 'every point on A' : solution(s) ? solution(s).map(x => fmt(x)).join(', ') : s.mode === 'parallel' ? 'none' : '(t, 3 − t), every real t' },
      { label: 'replacement multiplier m', value: s => s.mode === 'original' ? fmt(s.m) : '—' },
      { label: 'original right-side change Δs', value: s => s.mode === 'sensitive' ? fmt(s.delta, 4) : '—' },
      { label: 'Δy / Δs in original units', value: s => s.mode === 'sensitive' ? '1000' : '—' }
    ],
    steps: [
      { title: 'Which pair satisfies both requirements?', see: 'The blue line A is x + y = 7. Each of its points meets that requirement. Which point will also meet the second requirement?', say: 'a solution must be on every line in the system.',
        enter(api) { enter(api, {}); } },
      { title: 'Add the second equation', see: 'The orange dashed line B is 2x + y = 11. Its crossing with blue A is the yellow point (4, 3). Substituting that pair makes both equations true.', say: 'four plus three is seven, and two times four plus three is eleven.',
        enter(api) { enter(api, { second: true }); } },
      { title: 'Replace B and keep A', see: 'Orange B turns as m moves from 0 to −1 in B + mA; the faint grey line marks the original B. At the end B − A is x = 4, while the yellow crossing stays at (4, 3). Add A back to undo the replacement.', say: 'replace the second equation by the second minus the first, and keep the first.',
        enter(api) { enter(api, { second: true }, { m: -1 }); } },
      { title: 'Let the two directions become the same', see: 'Here blue A is x + y = 3 and orange B starts as x − y = 1. Orange turns about (2, 1) until it is 2x + 2y = 6, the same line twice. D reaches 0 and B − 2A becomes 0 = 0; the yellow dots are examples from infinitely many shared points.', say: 'zero equals zero adds no requirement; the first equation still remains.',
        enter(api) { enter(api, { mode: 'family', second: true }, { gap: 0 }); } },
      { title: 'Parallel does not mean the same line', see: 'Blue A stays x + y = 3, but orange B is now 2x + 2y = 7. D is still 0, yet B − 2A is 0 = 1. No point can satisfy both requirements.', say: 'zero equals one is false, so the system has no solution.',
        enter(api) { enter(api, { mode: 'parallel', second: true }); } },
      { title: 'Almost the same direction', see: 'Blue is x + y = 2 and orange is x + 1.001y = 2.001, exactly as in the lesson. They look almost identical at this scale, but D = 0.001 is nonzero and the yellow crossing is (1, 1). The grey ring marks this starting solution.', say: 'the solution is unique, but uniqueness does not promise stability.',
        enter(api) { enter(api, { mode: 'sensitive', second: true }); } },
      { title: 'Move only one right side', see: 'The orange right side rises from 2.001 to 2.002 while blue stays fixed. The yellow crossing moves from (1, 1) to (0, 2): a change of 0.001 moves each unknown by 1. Subtraction gives 0.001y = 0.002 at the end, so y = 2 in exact arithmetic.', say: 'a change of one thousandth in one right side changes each unknown by one.',
        enter(api) { enter(api, { mode: 'sensitive', second: true }, { delta: 0.001 }); } },
      { title: 'Uniqueness and sensitivity are different claims', see: 'Multiply both displayed equations by 1000: the lines and the yellow solution (0, 2) stay fixed, but D becomes 1000. D ≠ 0 identifies a unique solution; its size alone is not a scale-independent measure of sensitivity. An exact solution also does not prove that measured data follow the model.', say: 'a unique exact solution may still be sensitive to the data.',
        enter(api) { enter(api, { mode: 'sensitive', second: true, delta: 0.001, scaled: true }); } }
    ],
    controls: [
      { key: 'm', label: 'replace B by B + mA', min: -2, max: 1, step: 0.01, change(api) { api.set({ mode: 'original', second: true, scaled: false }); } },
      { key: 'gap', label: 'direction gap: 0 gives the same line', min: 0, max: 1, step: 0.01, change(api) { api.set({ mode: 'family', second: true, scaled: false }); } },
      { key: 'delta', label: 'sensitive example: original Δs', min: 0, max: 0.001, step: 0.00005, digits: 5, change(api) { api.set({ mode: 'sensitive', second: true }); } },
      { key: 'scaled', label: 'multiply both equations by 1000', type: 'check' }
    ],
    predict: [
      { q: 'For x + y = 7 and 2x + y = 11, subtract A from B. What is x?', answer: 4, tol: 0.005, digits: 0, explain: '(2x + y) − (x + y) = 11 − 7 gives x = 4; then y = 7 − 4 = 3.', reveal(api) { api.goto(2); } },
      { q: 'Keep x + y = 2 and set x + 1.001y = 2.002. What is y?', answer: 2, tol: 0.005, digits: 0, explain: 'Subtract: 0.001y = 0.002. Divide by 0.001 to get y = 2, then x = 2 − 2 = 0.', reveal(api) { api.goto(6); } }
    ]
  });
})();
