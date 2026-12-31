/* Lesson 025: its plane basis p,q and its one-row nullspace figure keep the inputs two-dimensional. */
(function () {
  'use strict';
  const C = Viz.colors, F = x => MathX.fmt(x, 2).replace(/-/g, '−'), pair = v => '(' + v.map(F).join(', ') + ')';
  const base = { mode: 'span', u: 0, v: 0, qy: -1, targetY: 2, combo: false, shade: false, t: 0, shift: 0, affine: false };
  const start = (api, values) => api.set(Object.assign({}, base, values));
  const matrix = s => [[1, 1], [1, s.qy]];
  const combination = s => MathX.mat2.apply(matrix(s), [s.u, s.v]);
  const input = s => [4 * s.shift - 2 * s.t, s.t];
  const dependent = s => s.qy === 1;
  function clippedLine(p, slope, intercept, color, dash) {
    const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin;
    const ymin = b.ymin + 0.12 * h, ymax = b.ymax - 0.09 * h;
    let lo = b.xmin + 0.04 * w, hi = b.xmax - 0.04 * w;
    if (slope !== 0) { const x1 = (ymin - intercept) / slope, x2 = (ymax - intercept) / slope; lo = Math.max(lo, Math.min(x1, x2)); hi = Math.min(hi, Math.max(x1, x2)); }
    if (lo <= hi) p.line(lo, slope * lo + intercept, hi, slope * hi + intercept, { color, dash: dash || [], width: 2.5 });
  }
  Viz.page({
    view: { xmin: -4.5, xmax: 5.5, ymin: -2.5, ymax: 5.5, equal: true },
    state: base,
    draw(p, s) {
      const r = combination(s), x = input(s), span = s.mode === 'span';
      const pts = span ? [[0, 0], [1, 1], [1, s.qy], [4, s.targetY], ...(s.combo ? [[s.u, s.u], r] : [])] : [[0, 0], [4 * s.shift, 0], x];
      p.setView({ xmin: Math.min(-4.5, ...pts.map(v => v[0] - 1)), xmax: Math.max(5.5, ...pts.map(v => v[0] + 1)),
        ymin: Math.min(-2.5, ...pts.map(v => v[1] - 0.9)), ymax: Math.max(5.5, ...pts.map(v => v[1] + 0.9)) });
      p.clear(); const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, mid = (b.xmin + b.xmax) / 2;
      if (span && s.shade && !dependent(s)) p.rect(b.xmin + 0.04 * w, b.ymin + 0.12 * h, 0.92 * w, 0.79 * h, { fill: C.blue, fillAlpha: 0.06, width: 0 });
      p.grid({ step: 1 }).axes({ step: 2, xlabel: span ? 'first component' : 'input x₁', ylabel: span ? 'second component' : 'input x₂' });
      if (span) {
        if (s.shade && dependent(s)) clippedLine(p, 1, 0, C.blue);
        p.arrow(0, 0, 1, 1, { color: C.teal, width: 3 }); p.text('p', 1, 1, { color: C.teal, dx: -18, dy: -12 });
        p.arrow(0, 0, 1, s.qy, { color: C.orange, width: 2, dash: [5, 4] }); p.text('q', 1, s.qy, { color: C.orange, dx: 13, dy: 14 });
        p.dot(4, s.targetY, { color: C.blue, ring: true, r: 10 }); p.text('target', 4, s.targetY, { color: C.blue, dx: 12, dy: -20 });
        if (s.combo) {
          p.arrow(0, 0, s.u, s.u, { color: C.teal, width: 4, alpha: 0.7 });
          p.arrow(s.u, s.u, ...r, { color: C.orange, width: 3, dash: [7, 4] });
          p.dot(...r, { color: C.yellow, r: 5 }); p.text('up + vq', ...r, { color: C.yellow, dx: -12, dy: 23, align: 'right' });
        }
        p.text(dependent(s) ? 'q = p: span is the line y = x' : 'q = (1, ' + F(s.qy) + '): independent of p', mid, b.ymin + 0.06 * h, { color: C.text, align: 'center' });
      } else {
        clippedLine(p, -0.5, 0, C.blue);
        if (s.affine) clippedLine(p, -0.5, 2 * s.shift, C.orange, [8, 5]);
        const xp = [4 * s.shift, 0];
        if (s.affine) { p.dot(...xp, { color: C.orange, ring: true, r: 8 }); p.text('xₚ', ...xp, { color: C.orange, dx: 12, dy: 23 }); }
        p.arrow(...xp, ...x, { color: C.teal, width: 4 }); p.dot(...x, { color: C.yellow, r: 6 });
        const right = x[0] > mid;
        p.text(s.affine ? 'xₚ + t(−2, 1)' : 't(−2, 1)', ...x, { color: C.yellow, dx: right ? -12 : 12, dy: -22, align: right ? 'right' : 'left' });
        // Label lines at separate interior points; positions follow the visible bounds.
        const lx = MathX.clamp(b.xmin + 0.22 * w, -3, -1), ly = -0.5 * lx;
        p.text('null(A)', lx, ly, { color: C.blue, dx: -10, dy: 20, align: 'right' });
        if (s.affine && s.shift > 0.1) p.text('Ax = ' + F(4 * s.shift), 1.5, -0.75 + 2 * s.shift, { color: C.orange, dx: 10, dy: -17 });
        p.text('A = [1 2]    Ax = x₁ + 2x₂', mid, b.ymin + 0.06 * h, { color: C.text, align: 'center' });
      }
    },
    readouts: [
      { label: 'coefficients (u, v)', value: s => s.mode === 'span' ? pair([s.u, s.v]) : '—' },
      { label: 'combination up + vq', value: s => s.mode === 'span' ? pair(combination(s)) : '—' },
      { label: 'target coordinates in (p, q)', value: s => s.mode !== 'span' ? '—' : dependent(s) ? (s.targetY === 4 ? 'any u + v = 4' : 'unreachable') : pair([(s.targetY - 4 * s.qy) / (1 - s.qy), (4 - s.targetY) / (1 - s.qy)]) },
      { label: 'input x = xₚ + t(−2, 1)', value: s => s.mode === 'null' ? pair(input(s)) : '—' },
      { label: 'Ax (one output number)', value: s => s.mode === 'null' ? input(s)[0] + 2 * input(s)[1] : '—', digits: 2 },
      { label: 'rank, nullity of A = [1 2]', value: s => s.mode === 'null' ? '1, 1' : '—' }
    ],
    steps: [
      { title: 'Can these arrows build the target?', see: 'Teal p = (1, 1) and dashed orange q = (1, −1) are the lesson’s plane basis. The blue ring marks its target x = (4, 2). Which coefficients build this target from p and q?',
        say: 'A span contains every vector I can build by scaling and adding the generators.', enter(api) { start(api, {}); } },
      { title: 'Take three steps along p', see: 'The teal scaled arrow grows from zero to 3p = (3, 3), with its tip marked in yellow. The blue target stays at (4, 2). Scaling p alone cannot reach it, because every multiple of p has equal components.',
        say: 'Three times p gives three, three, so I still need one, negative one.', enter(api) { start(api, { combo: true }); api.animate({ u: 3 }, 1800, 'inOut'); } },
      { title: 'Add q: the coordinates are unique', see: 'The dashed orange arrow grows from the teal tip to the target: 3p + q = (4, 2). The faint blue region represents the span, the whole plane, when real coefficients are unrestricted; the sliders cover only a finite range. Because p and q are independent, each target has exactly one coefficient pair; here it is (3, 1).',
        say: 'The columns p and q form a basis, and the target has unique coordinates three, one.', enter(api) { start(api, { combo: true, shade: true, u: 3 }); api.animate({ v: 1 }, 1800, 'inOut'); } },
      { title: 'Turn q onto the line of p', see: 'Keep coefficients (3, 1) fixed and move the second component of q from −1 to 1. At q = p, the span collapses to the blue line y = x, and the yellow combination ends at (4, 4). The fixed target (4, 2) is off that line, so no coefficients can reach it.',
        say: 'Dependent columns lose a reachable direction.', enter(api) { start(api, { combo: true, shade: true, u: 3, v: 1 }); api.animate({ qy: 1 }, 2600, 'inOut'); } },
      { title: 'A reachable target can lose unique coordinates', see: 'Keep q = p and switch the blue target to (4, 4), on the span line. As the coefficients change from (3, 1) to (1, 3), the two scaled arrows change but the yellow endpoint stays fixed. Every pair with u + v = 4 reaches this target, so its coordinates are not unique.',
        say: 'Spanning gives existence, and independence gives uniqueness.', enter(api) { start(api, { combo: true, shade: true, qy: 1, u: 3, v: 1, targetY: 4 }); api.animate({ u: 1, v: 3 }, 2400, 'inOut'); } },
      { title: 'Now look at inputs that a matrix sends to zero', see: 'Switch to the lesson’s nullspace picture: A = [1 2] sends an input (x₁, x₂) to the single number x₁ + 2x₂. The blue line is null(A), and the teal arrow follows t(−2, 1) as t goes from 0 to 1. The yellow input moves to (−2, 1), but its output remains 0.',
        say: 'Negative two plus twice one is zero, so this nonzero input is a null vector.', enter(api) { start(api, { mode: 'null' }); api.animate({ t: 1 }, 1800, 'inOut'); } },
      { title: 'Move the nullspace through a particular solution', see: 'The blue nullspace stays fixed while an orange copy moves to pass through xₚ = (4, 0). At the end it is the solution line Ax = 4: every point on it satisfies x₁ + 2x₂ = 4. These axes show inputs; A has one row, so each output is a single number.',
        say: 'The solution line is the nullspace translated through a particular solution.', enter(api) { start(api, { mode: 'null', affine: true }); api.animate({ shift: 1 }, 2200, 'inOut'); } },
      { title: 'Particular plus null gives every solution', see: 'Keep xₚ = (4, 0) fixed and increase t from 0 to 2. The teal displacement is t(−2, 1), and the yellow input reaches (0, 2) while Ax stays 4. Every solution has the form x = xₚ + t(−2, 1); the blue nullspace passes through zero, while this orange solution set does not.',
        say: 'Adding any null vector to a particular solution keeps the same output.', enter(api) { start(api, { mode: 'null', affine: true, shift: 1 }); api.animate({ t: 2 }, 2600, 'inOut'); } }
    ],
    controls: [
      { key: 'mode', label: 'space to inspect', type: 'choice', options: [['span', 'outputs: span of p and q'], ['null', 'inputs: nullspace and solutions']], change(api) { api.state.mode === 'span' ? start(api, { u: 3, v: 1, combo: true, shade: true }) : start(api, { mode: 'null', affine: true, shift: 1, t: 1 }); } },
      { key: 'u', label: 'coefficient u (span)', min: -4, max: 4, step: 0.05, change(api) { api.set({ mode: 'span', combo: true, shade: true }); } },
      { key: 'v', label: 'coefficient v (span)', min: -4, max: 4, step: 0.05, change(api) { api.set({ mode: 'span', combo: true, shade: true }); } },
      { key: 'qy', label: 'second component of q (span)', min: -1, max: 1, step: 0.05, change(api) { api.set({ mode: 'span', combo: true, shade: true }); } },
      { key: 't', label: 'null displacement t (inputs)', min: -1, max: 3, step: 0.05, change(api) { api.set({ mode: 'null' }); } },
      { key: 'shift', label: 'translate by xₚ = (4 × shift, 0)', min: 0, max: 1, step: 0.05, change(api) { api.set({ mode: 'null', affine: true }); } }
    ],
    predict: [
      { q: 'For p = (1, 1), q = (1, −1), and target (4, 2), what is the coefficient u of p?', answer: 3, tol: 0.005, digits: 0,
        explain: 'The equations are u + v = 4 and u − v = 2. Adding gives 2u = 6, so u = 3 and v = 1.', reveal(api) { start(api, { u: 3, v: 1, combo: true, shade: true }); } },
      { q: 'For A = [1 2], start at xₚ = (4, 0) and add t(−2, 1) with t = 2. What is the resulting first input coordinate?', answer: 0, tol: 0.005, digits: 0,
        explain: '4 + 2 × (−2) = 0; the second coordinate is 0 + 2 × 1 = 2. The output is still 0 + 2 × 2 = 4.', reveal(api) { start(api, { mode: 'null', affine: true, shift: 1, t: 2 }); } }
    ]
  });
})();
