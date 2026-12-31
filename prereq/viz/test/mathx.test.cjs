// Tests of prereq/viz/lib/mathx.js. Run from the repository root: node --test prereq/viz/test/
const test = require('node:test'), assert = require('node:assert');
const M = require('../lib/mathx.js');
const close = (a, b, tol) => assert.ok(Math.abs(a - b) <= (tol || 1e-9), a + ' is not within tolerance of ' + b);

test('riemann sums of x^2 on [0, 2]', () => {
  const f = x => x * x;
  close(M.riemann(f, 0, 2, 4, 'left'), 1.75); close(M.riemann(f, 0, 2, 4, 'right'), 3.75);
  close(M.riemann(f, 0, 2, 8, 'left'), 2.1875); close(M.riemann(f, 0, 2, 4, 'mid'), 2.625);
  close(M.riemann(f, 0, 2, 200, 'right') - M.riemann(f, 0, 2, 200, 'left'), 8 / 200, 1e-12);
  close(M.trapezoid(f, 0, 2, 4), 2.75);
});
test('slopes', () => {
  close(M.secantSlope(x => x * x, 3, 0.5), 6.5); close(M.derivative(Math.sin, 0), 1, 1e-9); close(M.derivative(x => x ** 3, 2), 12, 1e-6);
});
test('Taylor coefficients and polynomial values', () => {
  assert.deepStrictEqual(M.taylorCoeffs('exp', 3), [1, 1, 0.5, 1 / 6]);
  assert.deepStrictEqual(M.taylorCoeffs('sin', 5), [0, 1, 0, -1 / 6, 0, 1 / 120]);
  assert.deepStrictEqual(M.taylorCoeffs('cos', 4), [1, 0, -0.5, 0, 1 / 24]);
  assert.deepStrictEqual(M.taylorCoeffs('log1p', 3), [0, 1, -0.5, 1 / 3]);
  close(M.polyval([1, 2, 3], 2), 17); close(M.polyval(M.taylorCoeffs('exp', 12), 1), Math.E, 1e-8);
  assert.throws(() => M.taylorCoeffs('tan', 3));
});
test('Euler steps for y\' = y', () => {
  const pts = M.euler((t, y) => y, 0, 1, 0.5, 2);
  assert.deepStrictEqual(pts, [[0, 1], [0.5, 1.5], [1, 2.25]]);
});
test('gradient, Hessian and gradient descent', () => {
  const f = (x, y) => 1.5 - 0.2 * x * x - 0.35 * y * y, g = M.grad2(f, 1, 1);
  close(g[0], -0.4, 1e-8); close(g[1], -0.7, 1e-8);
  const H = M.hessian2((x, y) => x * x + 3 * x * y + 2 * y * y, 0.3, -0.2);
  close(H[0][0], 2, 1e-5); close(H[0][1], 3, 1e-5); close(H[1][1], 4, 1e-5);
  const path = M.gradientDescent((x, y) => [2 * x, 2 * y], [1, -2], 0.25, 2);
  assert.deepStrictEqual(path, [[1, -2], [0.5, -1], [0.25, -0.5]]);
});
test('level curves by marching squares', () => {
  const segs = M.contourSegments((x, y) => x * x + y * y, 1, -2, 2, -2, 2, 80);
  assert.ok(segs.length > 100);
  segs.forEach(g => g.forEach(p => close(Math.hypot(p[0], p[1]), 1, 2e-3)));       // every end point lies on the unit circle
  const total = segs.reduce((t, g) => t + Math.hypot(g[1][0] - g[0][0], g[1][1] - g[0][1]), 0);
  close(total, 2 * Math.PI, 1e-2);                                                  // and the pieces add up to its length
  assert.deepStrictEqual(M.contourSegments((x, y) => x + y, 100, -1, 1, -1, 1, 10), []);
  const line = M.contourSegments((x, y) => y - 0.25, 0, 0, 1, 0, 1, 4);             // a level that passes exactly through grid points
  line.forEach(g => g.forEach(p => close(p[1], 0.25, 1e-12)));
});
test('2 by 2 matrices', () => {
  const A = [[2, 1], [1, 2]];
  assert.deepStrictEqual(M.mat2.apply(A, [1, -1]), [1, -1]); close(M.mat2.det(A), 3);
  assert.deepStrictEqual(M.mat2.mul([[1, 2], [3, 4]], [[0, 1], [1, 0]]), [[2, 1], [4, 3]]);
  const e = M.mat2.eig(A); assert.ok(e.real); close(e.values[0], 3); close(e.values[1], 1);
  e.vectors.forEach((v, i) => { const Av = M.mat2.apply(A, v); close(Av[0], e.values[i] * v[0]); close(Av[1], e.values[i] * v[1]); close(Math.hypot(v[0], v[1]), 1); });
  const d = M.mat2.eig([[2, 0], [0, 5]]); close(d.values[0], 5); assert.deepStrictEqual(d.vectors[0], [0, 1]); assert.deepStrictEqual(d.vectors[1], [1, 0]);
  const r = M.mat2.eig(M.mat2.rotation(Math.PI / 2)); assert.strictEqual(r.real, false); close(r.re, 0, 1e-12); close(r.im, 1, 1e-12);
  const B = [[3, 1], [0, 2]], s = M.mat2.svd(B);
  assert.ok(s.s[0] >= s.s[1] && s.s[1] >= 0); close(s.s[0] * s.s[1], Math.abs(M.mat2.det(B)), 1e-9);
  const rebuilt = M.mat2.mul(M.mat2.mul(s.U, [[s.s[0], 0], [0, s.s[1]]]), M.mat2.transpose(s.V));
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) close(rebuilt[i][j], B[i][j], 1e-9);
});
test('complex numbers and the compound path toward e^(i theta)', () => {
  assert.deepStrictEqual(M.cx.mul([1, 2], [3, -1]), [5, 5]); close(M.cx.abs([3, 4]), 5); close(M.cx.arg([0, 2]), Math.PI / 2);
  const path = M.cx.compoundPath(Math.PI, 2000), end = path[path.length - 1];
  assert.strictEqual(path.length, 2001); close(end[0], -1, 5e-3); close(end[1], 0, 5e-3);
});
test('discrete Fourier transform of a pure tone', () => {
  const N = 8, xs = Array.from({ length: N }, (_, n) => Math.cos(2 * Math.PI * 2 * n / N)), X = M.dft(xs);
  X.forEach((z, k) => { close(z[0], k === 2 || k === 6 ? 4 : 0, 1e-9); close(z[1], 0, 1e-9); });
});
test('chance helpers', () => {
  const r1 = M.rng(7), r2 = M.rng(7), a = [r1(), r1(), r1()], b = [r2(), r2(), r2()];
  assert.deepStrictEqual(a, b); a.forEach(x => assert.ok(x >= 0 && x < 1));
  close(M.normalPdf(0, 0, 1), 0.3989422804014327, 1e-15); close(M.binomialPmf(4, 2, 0.5), 0.375, 1e-15);
  close(M.mean([1, 2, 3, 6]), 3); close(M.variance([1, 2, 3, 6]), 3.5);
});
test('number formatting never prints minus zero', () => {
  assert.strictEqual(M.fmt(-0.0001, 2), '0.00'); assert.strictEqual(M.fmt(1.005, 1), '1.0'); assert.strictEqual(M.fmt(2.5), '2.500');
  assert.deepStrictEqual(M.linspace(0, 1, 5), [0, 0.25, 0.5, 0.75, 1]);
});
