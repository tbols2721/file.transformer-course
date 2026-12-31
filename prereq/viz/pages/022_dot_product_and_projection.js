/* Lesson 022 projects u onto v: keep the lesson's names and direction of projection. */
(function () {
  'use strict';
  const C = Viz.colors, DEG = Math.PI / 180, V = [1, 2], VN = Math.hypot(...V);
  const BASE = { angle: Math.atan2(1, 3) / DEG, length: Math.sqrt(10), layer: 0, amount: 1, zero: false, dragging: false };
  const reset = (api, values) => api.set(Object.assign({}, BASE, values));
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const vector = s => MathX.cx.cis(s.angle * DEG).map(x => x * s.length);
  const data = s => {
    const u = vector(s), d = dot(u, V), alpha = d / dot(V, V), p = V.map(x => alpha * x);
    return { u, d, alpha, p, r: u.map((x, i) => x - p[i]) };
  };
  const pair = v => '(' + v.map(x => Viz.fmt(x, 3)).join(', ') + ')';
  const explore = api => api.set({ layer: 2, amount: 1, dragging: false });

  Viz.page({
    view: { xmin: -5.2, xmax: 5.2, ymin: -5.2, ymax: 5.2, equal: true },
    state: Object.assign({}, BASE),
    draw(p, s) {
      const d = data(s), u = d.u, q = d.p, r = d.r, rn = Math.hypot(...r);
      p.clear().grid({ step: 1 }).axes({ step: 1, xlabel: 'first component', ylabel: 'second component' });
      if (!s.zero && s.layer >= 1) p.line(-2.2, -4.4, 2.2, 4.4, { color: C.dim, width: 1, dash: [4, 5] });
      if (!s.zero) {
        p.arrow(0, 0, ...V, { color: C.teal, width: 8 });
        p.text('v', ...V, { color: C.teal, dx: -14, dy: 18, align: 'right' });
      }
      if (!s.zero && s.layer >= 1) {
        const opacity = s.layer === 1 ? s.amount : 1;
        p.arrow(0, 0, ...q, { color: C.yellow, width: 5, alpha: opacity });
        p.dot(...q, { color: C.yellow, r: 4, alpha: opacity });
        p.text('p', ...q, { color: C.yellow, dx: -14, dy: -16, align: 'right', alpha: opacity });
        if (s.layer >= 2) {
          p.arrow(...q, ...u, { color: C.orange, width: 6, dash: [6, 4], alpha: s.amount });
          if (rn > 0.08) {
            const e = V.map(x => x / VN), n = r.map(x => x / rn), h = Math.min(0.24, rn / 3);
            p.path([[q[0] + h * e[0], q[1] + h * e[1]], [q[0] + h * (e[0] + n[0]), q[1] + h * (e[1] + n[1])], [q[0] + h * n[0], q[1] + h * n[1]]], { color: C.orange, width: 1.5, alpha: s.amount });
            p.text('r', (q[0] + u[0]) / 2, (q[1] + u[1]) / 2, { color: C.orange, dx: 12, dy: 16, alpha: s.amount });
          }
        }
      }
      p.arrow(0, 0, ...u, { color: C.blue, width: 2.5 });
      p.dot(...u, { color: C.blue, r: 6, ring: true });
      p.text('u', ...u, { color: C.blue, dx: 12, dy: -18 });
      if (s.zero) p.text('v = 0: no direction; α is undefined', 0, -4.7, { color: C.yellow, align: 'center' });
      else if (s.layer >= 2) p.text('r·v = ' + Viz.fmt(dot(r, V), 3), 0, -4.7, { color: C.orange, align: 'center' });
    },
    readouts: [
      { label: 'u', value: s => pair(vector(s)) },
      { label: 'v', value: s => pair(s.zero ? [0, 0] : V) },
      { label: 'u·v', value: s => s.zero ? 0 : data(s).d, digits: 3 },
      { label: 'signed shadow length (u·v)/‖v‖', value: s => s.zero ? 'undefined: v = 0' : data(s).d / VN, digits: 3 },
      { label: '‖v‖ × signed shadow length', value: s => s.zero ? 'undefined: v = 0' : VN * (data(s).d / VN), digits: 3 },
      { label: 'α = (u·v)/(v·v)', value: s => s.zero ? 'undefined: v = 0' : data(s).alpha, digits: 3 },
      { label: 'p = αv; r = u − p', value: s => s.zero ? 'coefficient formula is undefined' : pair(data(s).p) + '; ' + pair(data(s).r) },
      { label: 'r·v', value: s => s.zero ? 'coefficient formula is undefined' : dot(data(s).r, V), digits: 3 }
    ],
    steps: [
      { title: 'Which part lies along the fixed direction?', see: 'The blue vector is u = (3, 1); drag its ringed tip. The teal vector is v = (1, 2) and stays fixed. Which part of u lies along the line through v?',
        say: 'which part of u lies along v?', enter(api) { reset(api); } },
      { title: 'Drop a shadow onto the line', see: 'The grey line contains all multiples of v, and the yellow arrow p is the projection of u onto it. At the lesson values, p = (1, 2), so its yellow centre lies inside the teal arrow. The signed shadow length is positive along v and negative against v; multiplying it by ‖v‖ gives u·v.',
        say: 'u dot v is the norm of v times the signed length of the shadow.',
        enter(api) { reset(api, { layer: 1, amount: 0 }); api.animate({ amount: 1 }, 900, 'inOut'); } },
      { title: 'The remainder meets the line at a right angle', see: 'The orange arrow is r = u − p, drawn from the shadow tip to the blue tip. At the lesson values, r = (2, −1) and r·v = 0. The orange corner mark shows the perpendicular meeting; p plus r reaches u.',
        say: 'the residual is perpendicular to v, and p plus r equals u.',
        enter(api) { reset(api, { layer: 2, amount: 0 }); api.animate({ amount: 1 }, 900, 'inOut'); } },
      { title: 'Turn until the shadow disappears', see: 'The blue u turns at fixed length while teal v stays fixed. At the end they meet at a right angle: u·v = 0 and the yellow shadow is a point at the origin. The orange residual then reaches the blue tip from the origin.',
        say: 'at a right angle the dot product and the projection are zero.',
        enter(api) { reset(api, { layer: 2 }); api.animate({ angle: Math.atan2(2, 1) / DEG - 90 }, 1800, 'inOut'); } },
      { title: 'Beyond the right angle, the sign changes', see: 'The blue u turns farther, ending at (1, −3), while teal v stays fixed. Now u·v = −5 and the yellow shadow points against v. The orange residual still meets the line at a right angle.',
        say: 'a shadow against v gives a negative dot product.',
        enter(api) { reset(api, { layer: 2, angle: Math.atan2(2, 1) / DEG - 90 }); api.animate({ angle: Math.atan2(-3, 1) / DEG }, 1800, 'inOut'); } },
      { title: 'A zero vector cannot supply a direction', see: 'The teal direction is now v = (0, 0), so there is no line through a nonzero direction to draw. Both u·v and v·v are zero, and their quotient is undefined. The only multiple of v is the origin; every coefficient gives that same point.',
        say: 'the projection coefficient formula needs a nonzero direction.', enter(api) { reset(api, { layer: 2, zero: true }); } },
      { title: 'The formula records the geometry', see: 'The lesson vectors return: blue u, teal v, yellow p and orange r. For v ≠ 0, p = ((u·v)/(v·v))v and r = u − p has r·v = 0. Drag the blue tip or change its angle and length to watch the same perpendicular split.',
        say: 'p equals u dot v divided by v dot v, times v; the residual is perpendicular to v.',
        enter(api) { reset(api, { layer: 2, angle: Math.atan2(-3, 1) / DEG }); api.animate({ angle: BASE.angle }, 1800, 'inOut'); } }
    ],
    controls: [
      { key: 'angle', label: 'angle of u from the horizontal (degrees)', min: -180, max: 180, step: 0.1, digits: 1, change: explore },
      { key: 'length', label: 'length of u', min: 0, max: 4, step: 0.01, digits: 2, change: explore },
      { key: 'zero', label: 'set v to the zero vector', type: 'check' }
    ],
    predict: [
      { q: 'Keep v = (1, 2), but set u = (2, 0). What is the coefficient α = (u·v)/(v·v)?', answer: 0.4, tol: 0.005, digits: 3,
        explain: 'u·v = 2 × 1 + 0 × 2 = 2; v·v = 1 + 4 = 5. Hence α = 2/5 = 0.4.',
        reveal(api) { reset(api, { layer: 2, angle: 0, length: 2 }); } },
      { q: 'Keep v = (1, 2), but set u = (−3, −1). What is u·v?', answer: -5, tol: 0.005, digits: 3,
        explain: '(−3) × 1 + (−1) × 2 = −3 − 2 = −5. The shadow points against v.',
        reveal(api) { reset(api, { layer: 2, angle: BASE.angle - 180 }); } }
    ],
    init(api) {
      api.plot.onDrag((x, y, phase) => {
        const u = vector(api.state);
        if (phase === 'down') api.set({ dragging: Math.hypot(api.plot.sx(x) - api.plot.sx(u[0]), api.plot.sy(y) - api.plot.sy(u[1])) < 22 });
        if (api.state.dragging) api.set({ angle: Math.hypot(x, y) > 1e-9 ? Math.atan2(y, x) / DEG : api.state.angle, length: MathX.clamp(Math.hypot(x, y), 0, 4), layer: 2, amount: 1 });
        if (phase === 'up') api.set({ dragging: false });
      });
    }
  });
})();
