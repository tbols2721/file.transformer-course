/* Lesson 045: the surface z = f(x, y) for the lesson's own f(x, y) = x^2 y + 3y, its two slices through (2, 1),
   their slopes 4 and 7, the tangent plane, and the gradient arrow. Heights are drawn at one tenth of their size. */
(function () {
  'use strict';
  const C = Viz.colors, XR = 3, YR = 2, K = 0.1;                 // K: the vertical scale of the drawing
  const f = (x, y) => x * x * y + 3 * y;
  const fx = (x, y) => 2 * x * y, fy = (x, y) => x * x + 3;      // the partial derivatives, by the power rule
  let o = null;                                                  // the objects of the scene

  Viz.page({
    state: { x0: 2, y0: 1, sliceX: false, sliceY: false, plane: false, grad: false },
    scene3d: {
      orbit: { theta: -1.15, phi: 1.0, r: 12.5, target: [0, 0, 0] },
      setup(scene) {
        scene.floor(3, 1, 0x3a4354); scene.axes(XR + 0.4, 2.8);
        o = {
          surf: scene.surface((x, y) => K * f(x, y), { xmin: -XR, xmax: XR, ymin: -YR, ymax: YR, n: 60, opacity: 0.72 }),
          P: scene.point([0, 0, 0], C.white, 0.085), foot: scene.point([0, 0, 0], C.dim, 0.05), drop: scene.polyline([[0, 0, 0], [0, 0, 1]], C.dim),
          sx: scene.polyline([[0, 0, 0], [1, 0, 0]], C.teal), tx: scene.polyline([[0, 0, 0], [1, 0, 0]], C.teal),
          sy: scene.polyline([[0, 0, 0], [1, 0, 0]], C.orange), ty: scene.polyline([[0, 0, 0], [1, 0, 0]], C.orange),
          plane: scene.patch(0, 0, 0, 0, 0, 0.9, C.pink, 0.42),
          g: scene.arrow([0, 0, 0], [1, 0, 0], C.yellow), up: scene.arrow([0, 0, 0], [1, 0, 0], C.yellow),
          lp: scene.label([0, 0, 0], 'P', C.white), lg: scene.label([0, 0, 0], '∇f', C.yellow),
          lx: scene.label([0, 0, 0], 'x-slice', C.teal), ly: scene.label([0, 0, 0], 'y-slice', C.orange)
        };
      },
      update(scene, s) {
        const x = s.x0, y = s.y0, z = K * f(x, y), a = K * fx(x, y), b = K * fy(x, y), L = 0.95, lift = 0.012;
        o.P.set([x, y, z]); o.foot.set([x, y, 0]); o.drop.set([[x, y, 0], [x, y, z]]); o.lp.set([x, y, z + 0.3]);
        o.sx.set(MathX.linspace(-XR, XR, 80).map(t => [t, y, K * f(t, y) + lift])); o.sy.set(MathX.linspace(-YR, YR, 60).map(t => [x, t, K * f(x, t) + lift]));
        o.tx.set([[x - L, y, z - a * L + lift], [x + L, y, z + a * L + lift]]); o.ty.set([[x, y - L, z - b * L + lift], [x, y + L, z + b * L + lift]]);
        o.plane.set(x, y, z + 0.006, a, b, 0.9);
        o.g.set([x, y, 0], [x + a, y + b, 0]);                   // the gradient on the floor, at one tenth of its length
        const n2 = a * a + b * b, k = n2 > 1e-9 ? 0.9 / Math.sqrt(n2 + n2 * n2) : 0;      // a step uphill along the tangent plane
        o.up.set([x, y, z + lift], [x + a * k, y + b * k, z + n2 * k + lift]);
        o.lg.set([x + a * 1.15, y + b * 1.15, 0.14]); o.lx.set([-XR - 0.1, y, K * f(-XR, y) + 0.25]); o.ly.set([x, YR + 0.1, K * f(x, YR) + 0.25]);
        o.sx.visible = o.tx.visible = o.lx.visible = s.sliceX; o.sy.visible = o.ty.visible = o.ly.visible = s.sliceY;
        o.plane.visible = s.plane; o.g.visible = o.up.visible = s.grad; o.lg.visible = s.grad && n2 > 1e-6;
      }
    },
    readouts: [
      { label: 'point (x, y)', value: s => '(' + Viz.fmt(s.x0, 2) + ', ' + Viz.fmt(s.y0, 2) + ')' },
      { label: 'height f(x, y)', value: s => f(s.x0, s.y0), digits: 3 },
      { label: '∂f/∂x = 2xy', value: s => fx(s.x0, s.y0), digits: 3 },
      { label: '∂f/∂y = x² + 3', value: s => fy(s.x0, s.y0), digits: 3 },
      { label: 'length of ∇f', value: s => Math.hypot(fx(s.x0, s.y0), fy(s.x0, s.y0)), digits: 3 }
    ],
    steps: [
      { title: 'A function of two inputs is a surface', see: 'The floor is the plane of inputs (x, y). Above each floor point the surface is drawn at the height f(x, y) = x²y + 3y, the function of the lesson. Heights are drawn at one tenth of their size so that the picture fits; the numbers under the picture are the true values. The white ball P sits above the floor point (2, 1), where f = 7. Drag to turn the picture.',
        say: 'z equals f of x and y. At the point two, one the height is seven.',
        enter(api) { api.set({ sliceX: false, sliceY: false, plane: false, grad: false }); api.animate({ x0: 2, y0: 1 }, 700); } },
      { title: 'Hold y at 1, let x vary: the x-slice', see: 'The teal curve is the surface cut by the wall y = 1. Along it only x changes: it is the parabola p(x) = x² + 3 of the lesson. The short teal line is its tangent at P. Its slope is the partial derivative ∂f/∂x = 2xy = 4.',
        say: 'the partial derivative of f with respect to x, at two, one, is four.',
        enter(api) { api.set({ sliceX: true, sliceY: false, plane: false, grad: false }); api.animate({ x0: 2, y0: 1 }, 500); } },
      { title: 'Hold x at 2, let y vary: the y-slice', see: 'The orange curve is the cut by the wall x = 2. It is the straight line q(y) = 7y, so it is its own tangent. Its slope is ∂f/∂y = x² + 3 = 7. At this point the surface climbs faster in the y direction than in the x direction.',
        say: 'the partial derivative of f with respect to y, at two, one, is seven.',
        enter(api) { api.set({ sliceX: true, sliceY: true, plane: false, grad: false }); } },
      { title: 'Two tangent lines span one plane', see: 'The pink patch is the plane through P that contains both tangent lines: z = 7 + 4(x − 2) + 7(y − 1). Near P the surface and the plane are hard to tell apart. This plane is the total derivative of f at (2, 1): one linear map that predicts the change in height for a small step in ANY direction, not only along the two slices.',
        say: 'the change in f is about four times the change in x, plus seven times the change in y.',
        enter(api) { api.set({ sliceX: true, sliceY: true, plane: true, grad: false }); } },
      { title: 'Put the two slopes in one arrow: the gradient', see: 'The yellow arrow on the floor is the gradient ∇f = (∂f/∂x, ∂f/∂y) = (4, 7), drawn from the floor point (2, 1) at one tenth of its length. It points in the floor direction in which the height grows fastest; the second yellow arrow shows that climb on the surface. Its true length, 8.062, is the slope in that steepest direction.',
        say: 'the gradient of f at two, one is the vector four, seven.',
        enter(api) { api.set({ sliceX: false, sliceY: false, plane: true, grad: true }); } },
      { title: 'Move the point: the slopes belong to the point', see: 'The ball slides to (0, 1). There the x-slice is at the bottom of its parabola, so ∂f/∂x = 0 and its tangent is level, while ∂f/∂y = 3 is not zero. The gradient is (0, 3): it points straight along y. One partial derivative being zero does not make the gradient zero.',
        say: 'at the point zero, one the gradient of f is the vector zero, three.',
        enter(api) { api.set({ sliceX: true, sliceY: true, plane: true, grad: true }); api.animate({ x0: 0, y0: 1 }, 2600, 'inOut'); } }
    ],
    controls: [
      { key: 'x0', label: 'x of the floor point', min: -2.6, max: 2.6, step: 0.05, digits: 2 },
      { key: 'y0', label: 'y of the floor point', min: -1.7, max: 1.7, step: 0.05, digits: 2 },
      { key: 'sliceX', label: 'x-slice (y held), and its tangent', type: 'check' },
      { key: 'sliceY', label: 'y-slice (x held), and its tangent', type: 'check' },
      { key: 'plane', label: 'tangent plane', type: 'check' },
      { key: 'grad', label: 'gradient arrow', type: 'check' }
    ],
    predict: [
      { q: 'By hand, with f(x, y) = x²y + 3y: what is ∂f/∂x at the point (1, −2)?', answer: -4, tol: 0.005, digits: 0,
        explain: '∂f/∂x = 2xy, and 2 × 1 × (−2) = −4. Negative: stepping in the +x direction from there goes down.', reveal(api) { api.set({ sliceX: true, grad: true }); api.animate({ x0: 1, y0: -1.7 }, 1200); } },
      { q: 'From (2, 1) take the small step dx = 0.1, dy = −0.1. Using the tangent plane, by how much does f change?', answer: -0.3, tol: 0.005, digits: 1,
        explain: '4 × 0.1 + 7 × (−0.1) = 0.4 − 0.7 = −0.3. (The true change is f(2.1, 0.9) − f(2, 1) = 6.669 − 7 = −0.331: the plane is an approximation, good for small steps.)' }
    ]
  });
})();
