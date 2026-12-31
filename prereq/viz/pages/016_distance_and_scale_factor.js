/* Lesson 016: perpendicular lengths, the area proof, and uniform scaling. */
(function () {
  'use strict';
  const C = Viz.colors, base = { mode: 'distance', qx: 2, qy: 6, legs: 0, diagonal: 0, triangles: 0, centre: false, scale: 1, dragging: false };
  const start = (api, values) => api.set(Object.assign({}, base, values));
  const dx = s => s.qx + 1, dy = s => s.qy - 2, d2 = s => dx(s) ** 2 + dy(s) ** 2;
  const fmt = x => Viz.fmt(x, 2).replace('-', '−');
  Viz.page({
    view: { xmin: -2, xmax: 8, ymin: -1, ymax: 8, equal: true, margin: 36 }, state: base,
    draw(p, s) {
      p.clear();
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, cx = (b.xmin + b.xmax) / 2;
      if (s.mode === 'scale') {
        // Both rectangles use one length scale; room stays reserved for the slider maximum s = 3.
        const unit = Math.min(0.82 * w / 21, 0.68 * h / 11), y0 = b.ymin + 0.19 * h;
        const oldY = y0 + 8 * unit, oldX = cx - 3.5 * unit, newX = cx - 3.5 * s.scale * unit;
        p.rect(oldX, oldY, 7 * unit, 2 * unit, { color: C.teal, fill: C.teal, fillAlpha: 0.3 });
        p.rect(newX, y0, 7 * s.scale * unit, 2 * s.scale * unit, { color: C.orange, fill: C.orange, fillAlpha: 0.3 });
        p.text('7 × 2 m · 14 m²', cx, oldY + 2 * unit, { color: C.teal, align: 'center', dy: -18, size: 13 });
        p.text(fmt(7 * s.scale) + ' × ' + fmt(2 * s.scale) + ' m', cx, y0, { color: C.orange, align: 'center', dy: 19, size: 13 });
        p.text('area = ' + fmt(14 * s.scale ** 2) + ' m²', cx, y0 + 2 * s.scale * unit, { color: C.orange, align: 'center', dy: -17, size: 13 });
        p.text('length × s · area × s²', cx, b.ymax - 0.06 * h, { color: C.yellow, align: 'center' });
        p.text('same metre scale in both rectangles', cx, b.ymin + 0.05 * h, { color: C.dim, align: 'center', size: 13 });
        return;
      }
      if (s.mode === 'area') {
        const n = MathX.clamp(Math.round(s.triangles), 0, 4); // never use fractional animation values as counts
        const pieces = [[[0, 0], [3, 0], [0, 4]], [[7, 0], [7, 3], [3, 0]], [[7, 7], [4, 7], [7, 3]], [[0, 7], [0, 4], [4, 7]]];
        p.rect(0, 0, 7, 7, { color: C.blue, width: 2 });
        for (let i = 0; i < n; i++) p.path(pieces[i], { color: C.blue, fill: C.blue, fillAlpha: 0.25, close: true });
        if (n === 4) p.path([[3, 0], [7, 3], [4, 7], [0, 4]], { close: true, color: C.yellow, fill: s.centre ? C.yellow : undefined, fillAlpha: 0.22 });
        const labels = n ? [['P', 3, 0, 0, 18], ['Q', 7, 3, 16, 0], ['R', 4, 7, 0, -18], ['S', 0, 4, -16, 0]] : [['A', 0, 0, -14, 16], ['B', 7, 0, 14, 16], ['C', 7, 7, 14, -16], ['D', 0, 7, -14, -16]];
        labels.forEach(([t, x, y, ox, oy]) => p.text(t, x, y, { color: C.dim, align: 'center', dx: ox, dy: oy }));
        if (s.centre) p.text('c² = 49 − 24 = 25', 3.5, 3.5, { color: C.yellow, align: 'center', size: 13 });
        else if (n) {
          p.line(0, 0, 3, 0, { color: C.teal, width: 3 }); p.line(3, 0, 7, 0, { color: C.orange, width: 3 });
          p.text('a = 3', 1.5, 0, { color: C.teal, align: 'center', dy: 38 }); p.text('b = 4', 5, 0, { color: C.orange, align: 'center', dy: 38 });
        }
        p.text(s.centre ? 'a² + b² = c²' : 'outer square: (3 + 4)² = 49', cx, b.ymax - 0.04 * h, { color: C.yellow, align: 'center', size: 13 });
        return;
      }
      p.grid({ step: 1 }).axes({ step: 2, xlabel: 'x', ylabel: 'y' });
      if (s.legs > 0) {
        p.line(-1, 2, -1 + dx(s) * s.legs, 2, { color: C.teal, width: 3, dash: [6, 4] });
        p.line(s.qx, 2, s.qx, 2 + dy(s) * s.legs, { color: C.orange, width: 3, dash: [2, 5] });
        p.text('Δx = ' + fmt(dx(s)), (s.qx - 1) / 2, 2, { color: C.teal, align: 'center', dy: 24, size: 13 });
        p.text('Δy = ' + fmt(dy(s)), s.qx, (s.qy + 2) / 2, { color: C.orange, align: s.qx > cx ? 'right' : 'left', dx: s.qx > cx ? -12 : 12, dy: Math.abs(dy(s)) < 0.5 ? -46 : 0, size: 13 });
        if (Math.abs(dx(s)) > 0.35 && Math.abs(dy(s)) > 0.35) {
          const a = -Math.sign(dx(s)) * 0.2, d = Math.sign(dy(s)) * 0.2;
          p.path([[s.qx + a, 2], [s.qx + a, 2 + d], [s.qx, 2 + d]], { color: C.dim, width: 1 });
        }
      }
      if (s.diagonal > 0) p.arrow(-1, 2, -1 + dx(s) * s.diagonal, 2 + dy(s) * s.diagonal, { color: C.yellow, width: 3 });
      p.dot(-1, 2, { color: C.blue, r: 6 }); p.dot(s.qx, s.qy, { color: C.blue, r: 7, ring: true });
      p.text('P', -1, 2, { color: C.blue, dx: -16, dy: -14 });
      p.text('Q', s.qx, s.qy, { color: C.blue, dx: 12, dy: dy(s) < 0 ? 18 : -18 });
      p.text(s.diagonal ? 'd² = Δx² + Δy² = ' + fmt(d2(s)) : 'perpendicular axes · same unit', cx, b.ymax - 0.05 * h, { color: C.yellow, align: 'center', size: 13 });
      if (s.diagonal) p.text('d = √(Δx² + Δy²) = ' + fmt(Math.sqrt(d2(s))), cx, b.ymin + 0.06 * h, { color: C.yellow, align: 'center', size: 13 });
    },
    readouts: [
      { label: 'Q / scale factor s', value: s => s.mode === 'scale' ? fmt(s.scale) : '(' + fmt(s.qx) + ', ' + fmt(s.qy) + ')' },
      { label: 'Δx, Δy / new sides', value: s => s.mode === 'scale' ? fmt(7 * s.scale) + ', ' + fmt(2 * s.scale) + ' m' : fmt(dx(s)) + ', ' + fmt(dy(s)) },
      { label: 'd² / new area', value: s => s.mode === 'scale' ? fmt(14 * s.scale ** 2) + ' m²' : s.diagonal || s.centre ? fmt(d2(s)) : '—' },
      { label: 'd / new perimeter', value: s => s.mode === 'scale' ? fmt(18 * s.scale) + ' m' : s.diagonal || s.centre ? fmt(Math.sqrt(d2(s))) : '—' }
    ],
    steps: [
      { title: 'How far apart are the points?', see: 'The blue points are P = (−1, 2) and Q = (2, 6). The axes are perpendicular and use the same unit. What is the straight distance between the points?',
        say: 'A distance measures the straight separation between two points.', enter(api) { start(api, {}); } },
      { title: 'Build the displacement from two legs', see: 'The dashed teal leg moves 3 units right; the dotted orange leg moves 4 units up. They form the displacement (Δx, Δy) = (3, 4). The grey corner mark shows their right angle.',
        say: 'Final minus initial gives three right and four up.', enter(api) { start(api, {}); api.animate({ legs: 1 }, 1600, 'inOut'); } },
      { title: 'Close the right triangle', see: 'The yellow arrow grows from P to Q and finishes with length 5. The squared distance is 3² + 4² = 9 + 16 = 25. The legs together have length 7; the straight distance is shorter.',
        say: 'Square the coordinate changes, add, then take the nonnegative square root.', enter(api) { start(api, { legs: 1 }); api.animate({ diagonal: 1 }, 1700, 'inOut'); } },
      { title: 'Why the squares add: build an outer square', see: 'The blue outer square has corners A, B, C, D and side a + b = 3 + 4 = 7. Its area is 49. These letters start a new construction: its P, Q, R, S will mark points on the sides, not the earlier coordinate pair.',
        say: 'Count the area of one square in two ways.', enter(api) { start(api, { mode: 'area' }); } },
      { title: 'Fit four copies of the right triangle', see: 'Four blue corner triangles appear, each with legs 3 and 4 and area 6. On the bottom side AP = 3 and PB = 4; the same split repeats around the square. The yellow boundary P, Q, R, S has four equal hypotenuses, and the two acute triangle angles at each corner leave a right angle, so it is a square.',
        say: 'Four congruent right triangles leave a square whose side is the hypotenuse.', enter(api) { start(api, { mode: 'area' }); api.animate({ triangles: 4 }, 2200, 'inOut'); } },
      { title: 'Subtract the triangles from the whole', see: 'The central square turns yellow. Its area is 49 − 4 × 6 = 25, which also equals 3² + 4². In symbols, (a + b)² − 2ab = a² + b² = c²; the right angle is essential.',
        say: 'For a right triangle, a squared plus b squared equals c squared.', enter(api) { start(api, { mode: 'area', triangles: 4, centre: true }); } },
      { title: 'A scale factor acts once per length', see: 'The teal rectangle is the lesson’s 7 m by 2 m rectangle, with area 14 m²; the orange copy grows as s goes from 1 to 3. It finishes at 21 m by 6 m with area 126 m² and perimeter 54 m. Lengths multiply by 3, while area multiplies by 9; both rectangles use the same metre scale.',
        say: 'Scaling both lengths by s multiplies the area by s squared.', enter(api) { start(api, { mode: 'scale' }); api.animate({ scale: 3 }, 2600, 'inOut'); } },
      { title: 'Move Q and keep the rule', see: 'Return to the blue points and drag the ring at Q, or use the coordinate sliders. The teal and orange legs, the yellow straight arrow, d² = Δx² + Δy² and d = √(Δx² + Δy²) update together. A zero leg leaves a segment, and coincident points give distance zero; the formula still holds.',
        say: 'The distance formula uses perpendicular coordinate changes with the same unit.', enter(api) { start(api, { legs: 1, diagonal: 1 }); } }
    ],
    controls: [
      { key: 'qx', label: 'Q: x coordinate', min: -1, max: 6, step: 0.1, change(api) { api.set({ mode: 'distance', legs: 1, diagonal: 1 }); } },
      { key: 'qy', label: 'Q: y coordinate', min: 1, max: 7, step: 0.1, change(api) { api.set({ mode: 'distance', legs: 1, diagonal: 1 }); } },
      { key: 'scale', label: 'rectangle scale factor s', min: 0.5, max: 3, step: 0.05, change(api) { api.set({ mode: 'scale' }); } }
    ],
    predict: [
      { q: 'Before closing the triangle: P = (−1, 2), Q = (2, 6). What is the squared distance?', answer: 25, tol: 0.005, digits: 0,
        explain: 'Δx = 2 − (−1) = 3 and Δy = 6 − 2 = 4. Then d² = 3² + 4² = 9 + 16 = 25.', reveal(api) { start(api, { legs: 1, diagonal: 1 }); } },
      { q: 'Before scaling: a rectangle measures 2 m by 7 m. Scale every length by 3. What is the new area in square metres?', answer: 126, tol: 0.005, digits: 0,
        explain: 'The new sides are 3 × 2 = 6 and 3 × 7 = 21. Their product is 126, also 3² × 14.', reveal(api) { start(api, { mode: 'scale', scale: 3 }); } }
    ],
    init(api) {
      api.plot.onDrag((x, y, phase) => {
        if (api.state.mode !== 'distance') return;
        if (phase === 'down') api.set({ dragging: Math.hypot(api.plot.sx(x) - api.plot.sx(api.state.qx), api.plot.sy(y) - api.plot.sy(api.state.qy)) < 22 });
        if (api.state.dragging) api.set({ qx: Math.round(10 * MathX.clamp(x, -1, 6)) / 10, qy: Math.round(10 * MathX.clamp(y, 1, 7)) / 10, legs: 1, diagonal: 1 });
        if (phase === 'up') api.set({ dragging: false });
      });
    }
  });
})();
