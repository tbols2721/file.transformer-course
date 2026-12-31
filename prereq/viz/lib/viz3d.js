/* viz3d.js: a small 3D stage on top of three.js, for the pictures that need depth
   (surfaces z = f(x, y), tangent planes, gradient arrows, descent paths).

   Mathematical convention: x to the right, y into the screen, z UP.
   Drag to turn the picture, scroll to move closer or farther.

   three.js (MIT licence) is loaded as a classic script: first from prereq/viz/vendor/three.min.js if that file
   exists, otherwise from a public CDN at a fixed version. See prereq/viz/README.md. */
(function (global) {
  'use strict';
  const VERSION = '0.149.0';
  const CDN = 'https://cdn.jsdelivr.net/npm/three@' + VERSION + '/build/three.min.js';
  const NEED = 'This picture is drawn in 3D with three.js ' + VERSION + ', and the library could not be loaded. ' +
    'Connect to the internet and reload, or save three.min.js of that version as prereq/viz/vendor/three.min.js.';

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script'); s.src = src; s.onload = resolve;
      s.onerror = () => { s.remove(); reject(new Error('cannot load ' + src)); }; document.head.appendChild(s);
    });
  }
  let loading = null;
  function load() {
    if (global.THREE) return Promise.resolve(global.THREE);
    if (!loading) {
      const here = document.currentScript ? document.currentScript.src : '';
      const base = (document.querySelector('script[src*="viz3d.js"]') || { src: here }).src.replace(/lib\/viz3d\.js.*$/, '');
      loading = loadScript(base + 'vendor/three.min.js').catch(() => loadScript(CDN)).then(() => {
        if (!global.THREE) throw new Error(NEED); return global.THREE;
      }, () => { throw new Error(NEED); });
    }
    return loading;
  }

  const STOPS = [[0.0, [0.13, 0.25, 0.62]], [0.35, [0.20, 0.60, 0.86]], [0.6, [0.25, 0.76, 0.65]], [0.85, [0.95, 0.80, 0.38]], [1.0, [0.98, 0.93, 0.70]]];
  function heightColor(t) {                    // t in [0, 1] -> [r, g, b]
    t = Math.min(1, Math.max(0, t));
    for (let i = 1; i < STOPS.length; i++) if (t <= STOPS[i][0]) {
      const a = STOPS[i - 1], b = STOPS[i], u = (t - a[0]) / (b[0] - a[0]);
      return [a[1][0] + (b[1][0] - a[1][0]) * u, a[1][1] + (b[1][1] - a[1][1]) * u, a[1][2] + (b[1][2] - a[1][2]) * u];
    }
    return STOPS[STOPS.length - 1][1];
  }

  class Scene3D {
    constructor(container, THREE, opts) {
      const T = this.T = THREE; this.el = container; opts = opts || {};
      // With ?still=1 in the address the last frame is kept, so that the picture can be copied (prereq/viz/tools/contact_sheet.js).
      this.renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: /[?&]still=1\b/.test(global.location ? global.location.search : '') });
      this.renderer.setPixelRatio(Math.min(2, global.devicePixelRatio || 1));
      this.renderer.setClearColor(0x0f1218, 1);
      container.appendChild(this.renderer.domElement);
      this.overlay = document.createElement('div'); this.overlay.className = 'viz-overlay'; container.appendChild(this.overlay);
      this.scene = new T.Scene();
      this.camera = new T.PerspectiveCamera(38, 1, 0.1, 500); this.camera.up.set(0, 0, 1);
      this.orbit = Object.assign({ theta: -1.05, phi: 1.1, r: 11, target: [0, 0, 0.5] }, opts.orbit || {});
      this.scene.add(new T.AmbientLight(0xffffff, 0.62));
      const sun = new T.DirectionalLight(0xffffff, 0.75); sun.position.set(4, -6, 10); this.scene.add(sun);
      this.labels = []; this.onChange = null;
      this._bind(); this.resize();
    }
    resize() {
      const r = this.el.getBoundingClientRect(), w = Math.max(200, r.width), h = Math.max(150, r.height);
      this.w = w; this.h = h; this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    }
    _bind() {
      const el = this.renderer.domElement; let down = null;
      el.style.touchAction = 'none'; el.style.cursor = 'grab';
      el.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; try { el.setPointerCapture(e.pointerId); } catch (err) { /* no capture: the drag still starts */ } el.style.cursor = 'grabbing'; });
      el.addEventListener('pointermove', e => {
        if (!down) return; const dx = e.clientX - down[0], dy = e.clientY - down[1]; down = [e.clientX, e.clientY];
        this.orbit.theta -= dx * 0.008; this.orbit.phi = Math.min(1.54, Math.max(0.08, this.orbit.phi - dy * 0.008));
        if (this.onChange) this.onChange();
      });
      const up = () => { down = null; el.style.cursor = 'grab'; };
      el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
      el.addEventListener('wheel', e => { e.preventDefault(); this.orbit.r = Math.min(60, Math.max(2, this.orbit.r * Math.exp(e.deltaY * 0.001))); if (this.onChange) this.onChange(); }, { passive: false });
    }
    render() {
      const o = this.orbit, t = o.target;
      const r = o.r * (this.camera.aspect < 1.25 ? 1.25 / this.camera.aspect : 1);      // a narrow stage: step back so the picture still fits
      this.camera.position.set(t[0] + r * Math.sin(o.phi) * Math.cos(o.theta), t[1] + r * Math.sin(o.phi) * Math.sin(o.theta), t[2] + r * Math.cos(o.phi));
      this.camera.lookAt(t[0], t[1], t[2]);
      this.renderer.render(this.scene, this.camera);
      const v = new this.T.Vector3();
      this.labels.forEach(l => {
        v.set(l.p[0], l.p[1], l.p[2]).project(this.camera);
        const hidden = !l.visible || v.z > 1 || v.z < -1;
        l.el.style.display = hidden ? 'none' : ''; l.el.style.left = ((v.x * 0.5 + 0.5) * this.w) + 'px'; l.el.style.top = ((-v.y * 0.5 + 0.5) * this.h) + 'px';
      });
    }
    _color(c) { return new this.T.Color(c); }
    /* Set the camera's distance and the point it looks at so that everything built so far is in view.
       A page's author cannot always judge the distance, so Viz.page calls this once after the first update,
       unless the page's orbit has fit: false. tight (default 0.78) scales the distance: 1 keeps the whole
       bounding sphere inside the view; smaller values come closer and may cut the far corners of a floor. */
    fit(tight) {
      const T = this.T, box = new T.Box3(), one = new T.Box3();
      this.scene.updateMatrixWorld(true);
      this.scene.traverse(o => {
        if (!o.geometry || !o.geometry.attributes || !o.geometry.attributes.position || !o.geometry.attributes.position.count) return;
        o.geometry.computeBoundingBox(); one.copy(o.geometry.boundingBox).applyMatrix4(o.matrixWorld);
        if (isFinite(one.min.x) && isFinite(one.max.x) && isFinite(one.min.y) && isFinite(one.max.y) && isFinite(one.min.z) && isFinite(one.max.z)) box.union(one);
      });
      if (box.isEmpty()) return this;
      const sphere = box.getBoundingSphere(new T.Sphere()), half = this.camera.fov * Math.PI / 360;
      if (!(sphere.radius > 0)) return this;
      this.orbit.r = (tight === undefined ? 0.78 : tight) * sphere.radius / Math.sin(half);
      this.orbit.target = [sphere.center.x, sphere.center.y, sphere.center.z];
      return this;
    }

    // Three axis lines through the origin with the letters x, y, z; len is the half-length in x and y.
    axes(len, zlen) {
      const T = this.T, L = len || 3, Z = zlen === undefined ? L : zlen, g = new T.Group();
      const mk = (a, b) => { const geo = new T.BufferGeometry().setFromPoints([new T.Vector3(...a), new T.Vector3(...b)]); return new T.Line(geo, new T.LineBasicMaterial({ color: 0x8b96a8 })); };
      g.add(mk([-L, 0, 0], [L, 0, 0])); g.add(mk([0, -L, 0], [0, L, 0])); g.add(mk([0, 0, 0], [0, 0, Z]));
      this.scene.add(g);
      this.label([L + 0.25, 0, 0], 'x', '#9aa4b5'); this.label([0, L + 0.25, 0], 'y', '#9aa4b5'); this.label([0, 0, Z + 0.25], 'z', '#9aa4b5');
      return g;
    }
    // A square grid on the floor z = 0, from -size to size, lines every step.
    floor(size, step, color) {
      const T = this.T, pts = [], s = size || 3, d = step || 1;
      for (let a = -s; a <= s + 1e-9; a += d) { pts.push(new T.Vector3(a, -s, 0), new T.Vector3(a, s, 0), new T.Vector3(-s, a, 0), new T.Vector3(s, a, 0)); }
      const g = new T.LineSegments(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({ color: color || 0x252c39 }));
      this.scene.add(g); return g;
    }
    /* The surface z = f(x, y) over a rectangle. Returns {mesh, update(f)}.
       o: {xmin, xmax, ymin, ymax, n (cells per side), opacity, wire (draw the cell edges), zmin, zmax (colour range)} */
    surface(f, o) {
      const T = this.T; o = Object.assign({ xmin: -3, xmax: 3, ymin: -3, ymax: 3, n: 56, opacity: 0.92, wire: true }, o || {});
      const n = o.n, count = (n + 1) * (n + 1), pos = new Float32Array(count * 3), col = new Float32Array(count * 3), idx = [];
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1; idx.push(a, b, d, a, d, c); }
      const geo = new T.BufferGeometry();
      geo.setAttribute('position', new T.BufferAttribute(pos, 3)); geo.setAttribute('color', new T.BufferAttribute(col, 3)); geo.setIndex(idx);
      // A see-through surface (opacity below 1) does not hide what lies under it: the floor, a foot point, a gradient arrow.
      const mesh = new T.Mesh(geo, new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide, transparent: o.opacity < 1, opacity: o.opacity, depthWrite: o.opacity >= 1 }));
      let wire = null;
      if (o.wire) { wire = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ color: 0x0f1218, transparent: true, opacity: 0.35 })); mesh.add(wire); }
      const fill = fn => {
        let lo = Infinity, hi = -Infinity; const zs = new Float32Array(count);
        for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
          const x = o.xmin + (o.xmax - o.xmin) * i / n, y = o.ymin + (o.ymax - o.ymin) * j / n, k = j * (n + 1) + i; let z = fn(x, y);
          if (!isFinite(z)) z = 0; zs[k] = z; pos[3 * k] = x; pos[3 * k + 1] = y; pos[3 * k + 2] = z; if (z < lo) lo = z; if (z > hi) hi = z;
        }
        if (o.zmin !== undefined) lo = o.zmin; if (o.zmax !== undefined) hi = o.zmax; const span = hi - lo || 1;
        for (let k = 0; k < count; k++) { const c = heightColor((zs[k] - lo) / span); col[3 * k] = c[0]; col[3 * k + 1] = c[1]; col[3 * k + 2] = c[2]; }
        geo.attributes.position.needsUpdate = true; geo.attributes.color.needsUpdate = true; geo.computeVertexNormals(); geo.computeBoundingSphere();
        if (wire) {
          const pts = [], every = Math.max(1, Math.round(n / 14)), P = k => new T.Vector3(pos[3 * k], pos[3 * k + 1], pos[3 * k + 2] + 0.004);
          for (let j = 0; j <= n; j += every) for (let i = 0; i < n; i++) pts.push(P(j * (n + 1) + i), P(j * (n + 1) + i + 1));
          for (let i = 0; i <= n; i += every) for (let j = 0; j < n; j++) pts.push(P(j * (n + 1) + i), P((j + 1) * (n + 1) + i));
          wire.geometry.dispose(); wire.geometry = new T.BufferGeometry().setFromPoints(pts);
        }
      };
      fill(f); this.scene.add(mesh);
      return { mesh, update: fill, set visible(v) { mesh.visible = v; } };
    }
    // An arrow from one point to another. Returns {set(from, to), visible}.
    arrow(from, to, color) {
      const T = this.T, a = new T.ArrowHelper(new T.Vector3(1, 0, 0), new T.Vector3(), 1, this._color(color || '#f2cc60').getHex());
      const set = (p, q) => {
        const d = new T.Vector3(q[0] - p[0], q[1] - p[1], q[2] - p[2]), len = d.length();
        a.visible = len > 1e-6 && api._v; if (len <= 1e-6) return;
        a.position.set(p[0], p[1], p[2]); a.setDirection(d.clone().normalize()); a.setLength(len, Math.min(0.32, len * 0.35), Math.min(0.16, len * 0.2));
      };
      const api = { object: a, _v: true, set, set visible(v) { api._v = v; a.visible = v; } };
      set(from, to); this.scene.add(a); return api;
    }
    // A small ball. Returns {set(p), visible}.
    point(p, color, radius) {
      const T = this.T, m = new T.Mesh(new T.SphereGeometry(radius || 0.09, 20, 14), new T.MeshLambertMaterial({ color: this._color(color || '#ffffff') }));
      m.position.set(p[0], p[1], p[2]); this.scene.add(m);
      return { object: m, set(q) { m.position.set(q[0], q[1], q[2]); }, set visible(v) { m.visible = v; } };
    }
    // A connected line through points [[x, y, z], ...]. Returns {set(points), visible}.
    polyline(points, color) {
      const T = this.T, line = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial({ color: this._color(color || '#ffffff') }));
      const set = pts => { line.geometry.dispose(); line.geometry = new T.BufferGeometry().setFromPoints(pts.map(p => new T.Vector3(p[0], p[1], p[2]))); };
      set(points); this.scene.add(line);
      return { object: line, set, set visible(v) { line.visible = v; } };
    }
    // A flat square patch: the plane z = z0 + a (x - x0) + b (y - y0), drawn for |x - x0|, |y - y0| <= half.
    patch(x0, y0, z0, a, b, half, color, opacity) {
      const T = this.T, geo = new T.BufferGeometry(), pos = new Float32Array(12);
      geo.setAttribute('position', new T.BufferAttribute(pos, 3)); geo.setIndex([0, 1, 2, 0, 2, 3]);
      const m = new T.Mesh(geo, new T.MeshBasicMaterial({ color: this._color(color || '#f778ba'), side: T.DoubleSide, transparent: true, opacity: opacity === undefined ? 0.45 : opacity, depthWrite: false }));
      const set = (X, Y, Z, A, B, H) => {
        const c = [[-H, -H], [H, -H], [H, H], [-H, H]];
        c.forEach((d, i) => { pos[3 * i] = X + d[0]; pos[3 * i + 1] = Y + d[1]; pos[3 * i + 2] = Z + A * d[0] + B * d[1]; });
        geo.attributes.position.needsUpdate = true; geo.computeBoundingSphere();
      };
      set(x0, y0, z0, a, b, half); this.scene.add(m);
      return { object: m, set, set visible(v) { m.visible = v; } };
    }
    // Text that stays readable while the picture turns. Returns {set(p, text), visible}.
    label(p, text, color) {
      const e = document.createElement('span'); e.textContent = text; e.style.color = color || '#e6e9ef'; this.overlay.appendChild(e);
      const l = { p: p.slice(), el: e, visible: true }; this.labels.push(l);
      return { set(q, t) { l.p = q.slice(); if (t !== undefined) e.textContent = t; }, set visible(v) { l.visible = v; } };
    }
  }

  function create(container, opts) { return load().then(T => new Scene3D(container, T, opts)); }
  global.Viz3D = { VERSION, CDN, load, create, Scene3D, heightColor };
})(typeof globalThis !== 'undefined' ? globalThis : this);
