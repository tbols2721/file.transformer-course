/* mathx.js: the small, pure calculations behind the moving pictures.
   No drawing here. Every function is tested by prereq/viz/test/mathx.test.cjs (run: node --test prereq/viz/test/). */
(function (global) {
  'use strict';
  const M = {};

  M.linspace = function (a, b, n) {            // n points from a to b inclusive
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = n === 1 ? a : a + (b - a) * i / (n - 1);
    return out;
  };
  M.clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  M.lerp = (a, b, t) => a + (b - a) * t;

  // ---- one variable -------------------------------------------------------------------------
  M.riemann = function (f, a, b, n, rule) {    // rule: 'left' | 'right' | 'mid'
    const dx = (b - a) / n; let s = 0;
    const shift = rule === 'right' ? 1 : rule === 'mid' ? 0.5 : 0;
    for (let i = 0; i < n; i++) s += f(a + (i + shift) * dx);
    return s * dx;
  };
  M.trapezoid = function (f, a, b, n) {
    const dx = (b - a) / n; let s = 0.5 * (f(a) + f(b));
    for (let i = 1; i < n; i++) s += f(a + i * dx);
    return s * dx;
  };
  M.secantSlope = (f, x, h) => (f(x + h) - f(x)) / h;
  M.derivative = (f, x, h) => { h = h || 1e-5; return (f(x + h) - f(x - h)) / (2 * h); };
  M.factorial = function (n) { let p = 1; for (let k = 2; k <= n; k++) p *= k; return p; };
  // Taylor coefficients c[k] of f about 0, so that f(x) is approximated by sum c[k] x^k.
  M.taylorCoeffs = function (name, degree) {
    const c = new Array(degree + 1).fill(0);
    for (let k = 0; k <= degree; k++) {
      if (name === 'exp') c[k] = 1 / M.factorial(k);
      else if (name === 'sin') c[k] = k % 2 === 1 ? (k % 4 === 1 ? 1 : -1) / M.factorial(k) : 0;
      else if (name === 'cos') c[k] = k % 2 === 0 ? (k % 4 === 0 ? 1 : -1) / M.factorial(k) : 0;
      else if (name === 'log1p') c[k] = k === 0 ? 0 : (k % 2 === 1 ? 1 : -1) / k;      // ln(1 + x)
      else if (name === 'geometric') c[k] = 1;                                         // 1 / (1 - x)
      else throw new Error('unknown function: ' + name);
    }
    return c;
  };
  M.polyval = function (c, x) { let s = 0; for (let k = c.length - 1; k >= 0; k--) s = s * x + c[k]; return s; };
  // Euler's method for y' = f(t, y): returns [[t0, y0], [t1, y1], ...] with n steps of size h.
  M.euler = function (f, t0, y0, h, n) {
    const out = [[t0, y0]]; let t = t0, y = y0;
    for (let i = 0; i < n; i++) { y = y + h * f(t, y); t = t0 + (i + 1) * h; out.push([t, y]); }
    return out;
  };

  // ---- two variables ------------------------------------------------------------------------
  M.grad2 = function (f, x, y, h) { h = h || 1e-5;
    return [(f(x + h, y) - f(x - h, y)) / (2 * h), (f(x, y + h) - f(x, y - h)) / (2 * h)]; };
  M.hessian2 = function (f, x, y, h) { h = h || 1e-4;
    const fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / (h * h);
    const fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / (h * h);
    const fxy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h * h);
    return [[fxx, fxy], [fxy, fyy]]; };
  // Gradient descent: returns the list of points visited, starting with p0.
  M.gradientDescent = function (grad, p0, lr, steps) {
    const path = [p0.slice()]; let p = p0.slice();
    for (let i = 0; i < steps; i++) { const g = grad(p[0], p[1]); p = [p[0] - lr * g[0], p[1] - lr * g[1]]; path.push(p); }
    return path;
  };

  /* The level curve f(x, y) = level inside a rectangle, as a list of short straight pieces [[x1, y1], [x2, y2]]
     (marching squares on an n by n grid: on each cell edge whose two ends lie on opposite sides of the level,
     the crossing point is found by linear interpolation). Draw the result with plot.segments(...). */
  M.contourSegments = function (f, level, xmin, xmax, ymin, ymax, n) {
    n = n || 60; const dx = (xmax - xmin) / n, dy = (ymax - ymin) / n, segs = [], v = [];
    for (let j = 0; j <= n; j++) { v.push(new Float64Array(n + 1)); for (let i = 0; i <= n; i++) v[j][i] = f(xmin + i * dx, ymin + j * dy) - level; }
    const cross = (x1, y1, a1, x2, y2, a2) => { const t = a1 / (a1 - a2); return [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t]; };
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x0 = xmin + i * dx, x1 = x0 + dx, y0 = ymin + j * dy, y1 = y0 + dy;
      const a = v[j][i], b2 = v[j][i + 1], c = v[j + 1][i + 1], d = v[j + 1][i], pts = [];
      if (!isFinite(a) || !isFinite(b2) || !isFinite(c) || !isFinite(d)) continue;
      if ((a < 0) !== (b2 < 0)) pts.push(cross(x0, y0, a, x1, y0, b2));
      if ((b2 < 0) !== (c < 0)) pts.push(cross(x1, y0, b2, x1, y1, c));
      if ((c < 0) !== (d < 0)) pts.push(cross(x1, y1, c, x0, y1, d));
      if ((d < 0) !== (a < 0)) pts.push(cross(x0, y1, d, x0, y0, a));
      if (pts.length === 2) segs.push([pts[0], pts[1]]);
      else if (pts.length === 4) { segs.push([pts[0], pts[1]]); segs.push([pts[2], pts[3]]); }
    }
    return segs;
  };

  // ---- 2 by 2 matrices, written [[a, b], [c, d]] ---------------------------------------------
  M.mat2 = {
    apply: (A, v) => [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]],
    mul: (A, B) => [[A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
                    [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]],
    det: A => A[0][0] * A[1][1] - A[0][1] * A[1][0],
    trace: A => A[0][0] + A[1][1],
    transpose: A => [[A[0][0], A[1][0]], [A[0][1], A[1][1]]],
    lerp: (A, B, t) => [[M.lerp(A[0][0], B[0][0], t), M.lerp(A[0][1], B[0][1], t)], [M.lerp(A[1][0], B[1][0], t), M.lerp(A[1][1], B[1][1], t)]],
    rotation: th => [[Math.cos(th), -Math.sin(th)], [Math.sin(th), Math.cos(th)]],
    // Real eigenvalues and unit eigenvectors, or {real: false} when the eigenvalues are complex.
    eig: function (A) {
      const tr = A[0][0] + A[1][1], det = M.mat2.det(A), disc = tr * tr / 4 - det;
      if (disc < 0) return { real: false, re: tr / 2, im: Math.sqrt(-disc) };
      const s = Math.sqrt(disc), l1 = tr / 2 + s, l2 = tr / 2 - s;
      const vec = function (l) {
        let v = Math.abs(A[0][1]) > 1e-12 ? [A[0][1], l - A[0][0]] : Math.abs(A[1][0]) > 1e-12 ? [l - A[1][1], A[1][0]]
          : (Math.abs(A[0][0] - l) <= Math.abs(A[1][1] - l) ? [1, 0] : [0, 1]);
        const n = Math.hypot(v[0], v[1]); return [v[0] / n, v[1] / n];
      };
      return { real: true, values: [l1, l2], vectors: [vec(l1), vec(l2)] };
    },
    // Singular value decomposition A = U diag(s) V^T with s[0] >= s[1] >= 0.
    svd: function (A) {
      const AtA = M.mat2.mul(M.mat2.transpose(A), A), e = M.mat2.eig(AtA);
      const s = [Math.sqrt(Math.max(0, e.values[0])), Math.sqrt(Math.max(0, e.values[1]))];
      let v1 = e.vectors[0], v2 = [-v1[1], v1[0]];
      const col = (v, sv, fallback) => { if (sv > 1e-12) { const u = M.mat2.apply(A, v); return [u[0] / sv, u[1] / sv]; } return fallback; };
      const u1 = col(v1, s[0], [1, 0]), u2 = col(v2, s[1], [-u1[1], u1[0]]);
      return { U: [[u1[0], u2[0]], [u1[1], u2[1]]], s: s, V: [[v1[0], v2[0]], [v1[1], v2[1]]] };
    }
  };

  // ---- complex numbers, written [re, im] ------------------------------------------------------
  M.cx = {
    mul: (z, w) => [z[0] * w[0] - z[1] * w[1], z[0] * w[1] + z[1] * w[0]],
    abs: z => Math.hypot(z[0], z[1]),
    arg: z => Math.atan2(z[1], z[0]),
    cis: th => [Math.cos(th), Math.sin(th)],
    // The points 1, (1 + i th/n), (1 + i th/n)^2, ..., (1 + i th/n)^n.
    compoundPath: function (th, n) { const w = [1, th / n]; const out = [[1, 0]]; let z = [1, 0];
      for (let k = 0; k < n; k++) { z = M.cx.mul(z, w); out.push(z); } return out; }
  };
  // Discrete Fourier transform, the direct sum: X[k] = sum_n x[n] e^(-2 pi i k n / N). Returns [[re, im], ...].
  M.dft = function (xs) {
    const N = xs.length, out = [];
    for (let k = 0; k < N; k++) { let re = 0, im = 0;
      for (let n = 0; n < N; n++) { const a = -2 * Math.PI * k * n / N; re += xs[n] * Math.cos(a); im += xs[n] * Math.sin(a); }
      out.push([re, im]); }
    return out;
  };

  // ---- chance -------------------------------------------------------------------------------
  M.rng = function (seed) {                    // mulberry32: a small seeded generator, numbers in [0, 1)
    let a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  };
  M.normalPdf = (x, mu, sigma) => Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
  M.binomialPmf = function (n, k, p) { let c = 1; for (let i = 0; i < k; i++) c = c * (n - i) / (i + 1); return c * p ** k * (1 - p) ** (n - k); };
  M.mean = xs => xs.reduce((s, x) => s + x, 0) / xs.length;
  M.variance = function (xs) { const m = M.mean(xs); return xs.reduce((s, x) => s + (x - m) * (x - m), 0) / xs.length; };

  // ---- display ------------------------------------------------------------------------------
  M.fmt = function (x, digits) {               // a number as short text: fixed digits, no "-0"
    if (!isFinite(x)) return String(x);
    const d = digits === undefined ? 3 : digits; let s = x.toFixed(d);
    if (parseFloat(s) === 0) s = (0).toFixed(d);
    return s;
  };

  global.MathX = M;
  if (typeof module !== 'undefined' && module.exports) module.exports = M;
})(typeof globalThis !== 'undefined' ? globalThis : this);
