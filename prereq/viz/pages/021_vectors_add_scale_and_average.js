/* Lesson 021: the vectors of the addition and scaling pictures, then its worked segment. */
(function () {
  'use strict';
  const C = Viz.colors, F = x => MathX.fmt(x, 2).replace(/-/g, '−');
  const pair = v => '(' + v.map(F).join(', ') + ')';
  const base = { mode: 'add', ax: 3, ay: 1, bx: 1, by: 2, slide: 0, diagonal: false, c: 1, t: 0, drag: '' };
  const start = (api, values) => api.set(Object.assign({}, base, values));
  const result = s => s.mode === 'scale' ? [s.c * s.ax, s.c * s.ay] : s.mode === 'mix' ?
    [MathX.lerp(s.ax, s.bx, s.t), MathX.lerp(s.ay, s.by, s.t)] : [s.ax + s.bx, s.ay + s.by];
  Viz.page({
    view: { xmin: -4.5, xmax: 10, ymin: -2.5, ymax: 6.8, equal: true },
    state: base,
    draw(p, s) {
      const a = [s.ax, s.ay], b = [s.bx, s.by], r = result(s), mix = s.mode === 'mix', scale = s.mode === 'scale';
      const ends = mix ? [-1, 2].map(t => [MathX.lerp(a[0], b[0], t), MathX.lerp(a[1], b[1], t)]) : [];
      // Include the full slider range after a drag. The original examples keep a fixed frame.
      const pts = [[0, 0], a, b, r, ...ends, ...(scale ? [-2, 3].map(c => a.map(x => c * x)) : [])];
      p.setView({ xmin: Math.min(-4.5, ...pts.map(v => v[0] - 1)), xmax: Math.max(10, ...pts.map(v => v[0] + 1)),
        ymin: Math.min(-2.5, ...pts.map(v => v[1] - 0.8)), ymax: Math.max(6.8, ...pts.map(v => v[1] + 0.8)) });
      p.clear().grid({ step: 1 }).axes({ step: 2, xlabel: 'first component', ylabel: 'second component' });
      const bounds = p.bounds(), mid = (bounds.xmin + bounds.xmax) / 2;
      const arrow = (v, color, name, dy) => {
        p.arrow(0, 0, v[0], v[1], { color, width: 3 }); p.dot(v[0], v[1], { color, ring: true, r: 8 });
        p.text(name, v[0], v[1], { color, dx: 12, dy });
      };
      if (mix) {
        p.line(...ends[0], ...ends[1], { color: C.dim, dash: [5, 5], width: 1 });
        p.line(...a, ...b, { color: C.blue, width: 5 });
      }
      if (scale) {
        p.line(-2 * a[0], -2 * a[1], 3 * a[0], 3 * a[1], { color: C.dim, dash: [5, 5], width: 1 });
        arrow(a, C.teal, 'v', -20);
        p.arrow(0, 0, ...r, { color: C.yellow, width: 4 }); p.dot(...r, { color: C.yellow, r: 5 });
        const right = r[0] > mid;
        p.text('cv', ...r, { color: C.yellow, dx: right ? -12 : 12, dy: 22, align: right ? 'right' : 'left' });
      } else {
        arrow(a, C.teal, mix ? 'P' : 'u', -20); arrow(b, C.orange, mix ? 'Q' : 'v', 20);
        if (mix) {
          p.dot(...r, { color: C.yellow, r: 6 }); p.text('R(t)', ...r, { color: C.yellow, dx: -12, dy: 26, align: 'right' });
        } else if (s.slide > 0) {
          const tail = a.map(x => x * s.slide), tip = [tail[0] + b[0], tail[1] + b[1]];
          p.arrow(...tail, ...tip, { color: C.orange, width: 3, dash: [6, 4] });
          if (s.diagonal) {
            p.line(...b, ...r, { color: C.teal, dash: [6, 4] });
            p.arrow(0, 0, ...r, { color: C.yellow, width: 4 });
            p.text('u + v', ...r, { color: C.yellow, dx: 12, dy: -15 });
          }
        }
      }
      const formula = scale ? 'cv = (' + F(s.c) + ' × ' + F(s.ax) + ', ' + F(s.c) + ' × ' + F(s.ay) + ')' : mix ?
        'R(t) = (1 − t)P + tQ = ' + pair(r) : s.diagonal ?
          '(' + F(s.ax) + ' + ' + F(s.bx) + ', ' + F(s.ay) + ' + ' + F(s.by) + ') = ' + pair(r) : 'Drag a ringed tip to change a vector';
      p.text(formula, mid, bounds.ymin + 0.07 * (bounds.ymax - bounds.ymin), { color: C.text, align: 'center', size: 14 });
    },
    readouts: [
      { label: 'teal vector / P', value: s => pair([s.ax, s.ay]) },
      { label: 'orange vector / Q (unused in scaling)', value: s => s.mode === 'scale' ? '—' : pair([s.bx, s.by]) },
      { label: 'u + v, cv, or R(t)', value: s => pair(result(s)) },
      { label: 'weights (1 − t, t) in segment mode', value: s => s.mode === 'mix' ? pair([1 - s.t, s.t]) : '—' },
      { label: 'R(t) on segment?', value: s => s.mode !== 'mix' ? '—' : (s.ax === s.bx && s.ay === s.by) || (s.t >= 0 && s.t <= 1) ? 'yes' : 'no' }
    ],
    steps: [
      { title: 'What does adding arrows mean?', see: 'Teal u = (3, 1) and orange v = (1, 2) start at the origin, as in the lesson’s parallelogram picture. Where should their sum end? Drag either ringed tip after the guided steps to try another pair.',
        say: 'To add vectors, I add the components in matching positions.', enter(api) { start(api, {}); } },
      { title: 'Move the second arrow to the first tip', see: 'A dashed orange copy of v moves without turning or stretching. Its tail reaches the teal tip (3, 1), and its tip reaches (4, 3). Following the arrows in order adds their displacements.',
        say: 'Three plus one is four, and one plus two is three.', enter(api) { start(api, {}); api.animate({ slide: 1 }, 1800, 'inOut'); } },
      { title: 'Both routes share the same corner', see: 'The dashed teal edge completes the parallelogram. The yellow diagonal is u + v = (4, 3), and the component sums below the arrows give the same answer. Reversing the order of the moves keeps the endpoint.',
        say: 'U plus v equals v plus u.', enter(api) { start(api, { slide: 1, diagonal: true }); } },
      { title: 'One scalar acts on every component', see: 'Now use v = (2, 1) from the lesson’s scaling picture, shown in teal. Yellow cv grows as c goes from 1 to 2, ending at (4, 2). The grey dashed line stays fixed because scaling does not turn the arrow onto another line.',
        say: 'Two times the vector two, one is the vector four, two.', enter(api) { start(api, { mode: 'scale', ax: 2, ay: 1 }); api.animate({ c: 2 }, 1800, 'inOut'); } },
      { title: 'Through zero, then into reverse', see: 'The yellow arrow shrinks as c moves from 2 through 0 to −1. At zero it is a dot with no direction; at −1 its tip is (−2, −1). Negative scaling reverses a nonzero vector along its existing line.',
        say: 'Negative one reverses the vector, and zero gives the zero vector.', enter(api) { start(api, { mode: 'scale', ax: 2, ay: 1, c: 2 }); api.animate({ c: -1 }, 2600, 'inOut'); } },
      { title: 'Weights pick a point on a segment', see: 'Teal P = (1, 4) and orange Q = (5, 2) are the lesson’s endpoints; the blue segment joins their tips. The yellow point R(t) moves from P to R(1/4) = (2, 3.50). Its weights are 3/4 on P and 1/4 on Q.',
        say: 'One quarter of the way from P to Q gives two, three and a half.', enter(api) { start(api, { mode: 'mix', ax: 1, ay: 4, bx: 5, by: 2 }); api.animate({ t: 0.25 }, 1600, 'inOut'); } },
      { title: 'Travel from one endpoint to the other', see: 'With P and Q fixed, t runs from 0 to 1. Yellow R(t) travels along the blue segment from P to Q. Throughout this interval both weights are nonnegative and their sum is 1.',
        say: 'The two weights add to one, and the point stays between the endpoints.', enter(api) { start(api, { mode: 'mix', ax: 1, ay: 4, bx: 5, by: 2 }); api.animate({ t: 1 }, 2600, 'inOut'); } },
      { title: 'The formula also leaves the segment', see: 'Now t moves from 1 to 2, and yellow R(t) passes Q to reach (9, 0). R(t) = (1 − t)P + tQ follows the whole line; for distinct P and Q it is on the segment exactly when 0 ≤ t ≤ 1. If you drag the tips together, R(t) stays at that one point for every t.',
        say: 'At t equals two, the weights are negative one and two, so the point lies beyond Q.', enter(api) { start(api, { mode: 'mix', ax: 1, ay: 4, bx: 5, by: 2, t: 1 }); api.animate({ t: 2 }, 1800, 'inOut'); } }
    ],
    controls: [
      { key: 'mode', label: 'operation', type: 'choice', options: [['add', 'addition'], ['scale', 'scaling'], ['mix', 'segment point']], change(api) {
        const mode = api.state.mode; start(api, mode === 'mix' ? { mode, ax: 1, ay: 4, bx: 5, by: 2, t: 0.25 } : mode === 'scale' ? { mode, ax: 2, ay: 1 } : { slide: 1, diagonal: true }); } },
      { key: 'c', label: 'scalar c (selects scaling)', min: -2, max: 3, step: 0.05, change(api) { api.set({ mode: 'scale' }); } },
      { key: 't', label: 'weight t (selects segment)', min: -1, max: 2, step: 0.01, change(api) { api.set({ mode: 'mix' }); } }
    ],
    predict: [
      { q: 'Use the lesson’s v = (2, 1). For c = −2, what is the first component of cv?', answer: -4, tol: 0.005, digits: 0,
        explain: 'Multiply the first component: (−2) × 2 = −4. The full vector is (−4, −2).', reveal(api) { start(api, { mode: 'scale', ax: 2, ay: 1, c: -2 }); } },
      { q: 'For P = (1, 4), Q = (5, 2), and t = 1/2, what is the second coordinate of R(t)?', answer: 3, tol: 0.005, digits: 0,
        explain: '(1/2) × 4 + (1/2) × 2 = 2 + 1 = 3. The midpoint is (3, 3).', reveal(api) { start(api, { mode: 'mix', ax: 1, ay: 4, bx: 5, by: 2, t: 0.5 }); } }
    ],
    init(api) {
      api.plot.onDrag((x, y, phase) => {
        const s = api.state, p = api.plot;
        if (phase === 'down') {
          const da = Math.hypot(p.sx(x) - p.sx(s.ax), p.sy(y) - p.sy(s.ay));
          const db = s.mode === 'scale' ? Infinity : Math.hypot(p.sx(x) - p.sx(s.bx), p.sy(y) - p.sy(s.by));
          api.set({ drag: Math.min(da, db) < 24 ? (da <= db ? 'a' : 'b') : '' });
        }
        if (s.drag) api.set({ [s.drag + 'x']: MathX.clamp(x, -4, 6), [s.drag + 'y']: MathX.clamp(y, -2, 4) });
        if (phase === 'up') api.set({ drag: '' });
      });
    }
  });
})();
