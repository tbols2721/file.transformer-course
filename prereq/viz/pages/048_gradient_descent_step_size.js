/* Lesson 048: a fixed window and fixed vertical scale compare finite quadratic trajectories. */
(function () {
  'use strict';
  const C = Viz.colors, K = 0.04, R = 3.3;
  const f = (x, y) => 3 * x * x + 2 * x * y + 3 * y * y;
  const grad = (x, y) => [6 * x + 2 * y, 2 * x + 6 * y];
  const L = MathX.mat2.eig([[6, 2], [2, 6]]).values[0];
  const count = s => MathX.clamp(Math.floor(s.k + 1e-9), 0, 6);
  const path = s => MathX.gradientDescent(grad, [2, 0], s.alpha, count(s));
  const point = s => path(s).slice(-1)[0];
  function walk(api, alpha, end) {
    api.set({ alpha, k: 0, contours: true, trail: true });
    api.animate({ k: end }, 3000, 'inOut');
  }
  let o;
  Viz.page({
    state: { alpha: 1 / 8, k: 0, contours: false, trail: false },
    scene3d: {
      orbit: { theta: -1.1, phi: 0.85, r: 18, target: [0, 0, 1] },
      setup(scene) {
        scene.floor(3.6, 0.6, C.grid); scene.axes(3.5, 3.8);
        o = { surf: scene.surface((x, y) => K * f(x, y), { xmin: -R, xmax: R, ymin: -R, ymax: R, n: 56, opacity: 0.3, wire: false }),
          ball: scene.point([2, 0, K * f(2, 0)], C.yellow, 0.09), foot: scene.polyline([[0, 0, 0], [1, 0, 0]], C.orange),
          drop: scene.polyline([[2, 0, 0], [2, 0, K * f(2, 0)]], C.dim),
          top: scene.polyline([[2, 0, 0], [2, 0, 1]], C.teal), shadow: scene.polyline([[0, 0, 0], [1, 0, 0]], C.orange),
          dots: Array.from({ length: 7 }, () => scene.point([0, 0, 0], C.teal, 0.045)),
          rings: [1, 4, 12, 24].map(level => scene.polyline(MathX.linspace(0, 2 * Math.PI, 121).map(t => {
            const u = Math.sqrt(level / 4) * Math.cos(t), v = Math.sqrt(level / 2) * Math.sin(t);
            return [(u + v) / Math.SQRT2, (u - v) / Math.SQRT2, 0];
          }), C.blue)),
          mark: scene.label([2, 0, 0.8], 'x₀', C.yellow),
          start: scene.label([2.2, -0.45, 0.08], 'start (2, 0)', C.dim) };
      },
      update(scene, s) {
        const pts = path(s), p = pts[pts.length - 1], z = K * f(...p), lift = 0.012;
        // Interpolate floor positions, then lift each to the surface; chords in space would float above it.
        const top = [];
        for (let i = 1; i < pts.length; i++) for (let j = 0; j <= 24; j++) {
          const x = MathX.lerp(pts[i - 1][0], pts[i][0], j / 24), y = MathX.lerp(pts[i - 1][1], pts[i][1], j / 24);
          top.push([x, y, K * f(x, y) + lift]);
        }
        o.top.set(top.length ? top : [[...p, z + lift]]); o.shadow.set(pts.map(q => [...q, 0]));
        o.top.visible = o.shadow.visible = s.trail && pts.length > 1;
        o.ball.set([...p, z]);
        o.foot.set(MathX.linspace(0, 2 * Math.PI, 49).map(t => [p[0] + 0.13 * Math.cos(t), p[1] + 0.13 * Math.sin(t), 0]));
        o.drop.set([[...p, 0], [...p, z]]);
        o.mark.set([p[0], p[1], z + 0.32], 'xₖ, k = ' + count(s));
        o.dots.forEach((dot, i) => { dot.visible = s.trail && i < pts.length - 1; if (i < pts.length) dot.set([...pts[i], K * f(...pts[i]) + lift]); });
        o.rings.forEach(ring => { ring.visible = s.contours; });
      }
    },
    readouts: [
      { label: 'update k', value: count, digits: 0 },
      { label: 'xₖ = (x, y)', value: s => '(' + point(s).map(x => Viz.fmt(x, 4)).join(', ') + ')' },
      { label: 'f(xₖ)', value: s => f(...point(s)), digits: 6 },
      { label: 'step size α (also η)', value: s => s.alpha, digits: 4 },
      { label: 'αL = ηL; L = 8', value: s => s.alpha * L, digits: 4 },
      { label: 'steep factor 1 − αL', value: s => 1 - s.alpha * L, digits: 4 }
    ],
    steps: [
      { title: 'How far should a downhill step go?', see: 'The height-shaded surface is f(x,y) = 3x² + 2xy + 3y², and the yellow iterate starts above (2, 0), where f = 12. How can a step against the gradient fail to reach the minimum? Heights are drawn at 0.04 times their values; all runs keep the same floor window and scale. The orange ring marks the iterate’s shadow, joined to it by a grey line.',
        say: 'The step size decides how far I move against the gradient.',
        enter(api) { api.set({ alpha: 1 / 8, k: 0, contours: false, trail: false }); } },
      { title: 'One update, checked by hand', see: 'Blue ellipses now mark equal values of f on the floor. With α = 1/8, the yellow point moves to (1/2, −1/2), where f = 1. The teal trace lies on the surface and the orange trace is its floor shadow; dots mark actual iterates, while the joins only connect them.',
        say: 'Subtract one eighth of the gradient from the starting point.',
        enter(api) { walk(api, 1 / 8, 1); } },
      { title: 'Small steps make slow progress', see: 'Restart at (2, 0) with α = 0.02 and reveal successive iterates along the teal and orange traces. Along the steep and shallow eigen-directions, the error factors are 0.84 and 0.92, both positive and below one. The point approaches the centre without changing sign in either eigen-coordinate.',
        say: 'Small positive steps shrink both error components slowly.',
        enter(api) { walk(api, 0.02, 6); } },
      { title: 'Balance the two curvatures', see: 'Restart with α = 1/6 and watch the teal iterates reach much nearer the centre in the same number of updates. The error factors are −1/3 and 1/3, so their magnitudes shrink faster than in the previous run. The orange shadow crosses the valley as its steep component changes sign.',
        say: 'For this quadratic, one sixth balances the two error factors.',
        enter(api) { walk(api, 1 / 6, 6); } },
      { title: 'Near the limit, overshoot still converges', see: 'Restart with α = 0.24, just below 2/L = 0.25. The steep error factor is −0.92, so the orange shadow zigzags across the valley while shrinking slowly. The shallow factor is 0.04; its component disappears much faster.',
        say: 'Overshooting can still converge when the error factor has magnitude below one.',
        enter(api) { walk(api, 0.24, 6); } },
      { title: 'At the boundary, the oscillation stays', see: 'At α = 0.25, the steep factor becomes −1 and the shallow factor becomes 0. After the first update, the teal iterate alternates between (−1, −1) and (1, 1), at height f = 8. The orange shadow repeats the same segment instead of closing on the centre.',
        say: 'At the boundary, the steep component flips sign without shrinking.',
        enter(api) { walk(api, 0.25, 6); } },
      { title: 'Above the boundary, one component grows', see: 'At α = 0.275, the steep factor is −1.2, so the teal iterates eventually climb and the orange shadow spreads outward. The first update still lowers f from 12 to 11.56; the shrinking shallow component briefly hides the unstable steep one. Here L = 8, and convergence from every start requires 0 < α < 2/L = 0.25. This start has a nonzero steep component, so this run diverges.',
        say: 'For this quadratic, the steepest curvature sets the step size limit.',
        enter(api) { walk(api, 0.275, 6); } }
    ],
    controls: [
      { key: 'alpha', label: 'step size α (also called η)', min: 0, max: 0.275, step: 0.001, digits: 4 },
      { key: 'k', label: 'updates shown k', min: 0, max: 6, step: 1, digits: 0, change(api) { api.set({ trail: true, contours: true }); } },
      { type: 'button', label: 'Replay this step size', click(api) { walk(api, api.state.alpha, 6); } }
    ],
    predict: [
      { q: 'From (2, 0), ∇f = (12, 4). With α = 1/8, what is f after one update?', answer: 1, tol: 0.005, digits: 0,
        explain: 'The new point is (2 − 12/8, 0 − 4/8) = (1/2, −1/2). Its value is 3/4 − 1/2 + 3/4 = 1.',
        reveal(api) { walk(api, 1 / 8, 1); } },
      { q: 'The Hessian eigenvalues are 8 and 4. What positive step size makes the steep error factor exactly −1?', answer: 0.25, tol: 0.0005, digits: 2,
        explain: 'Solve 1 − 8α = −1: 8α = 2, so α = 2/8 = 0.25. Equality gives an oscillation, not convergence from this start.',
        reveal(api) { walk(api, 0.25, 6); } }
    ]
  });
})();
