/* view_report.cjs: for every 2D page, how much of its declared view the picture really uses.

   A page's author who cannot see the picture tends to choose a view far larger than the drawing, and the drawing
   then sits small in its frame. This tool runs each page script without a browser (as the tests do), walks through
   the steps in order, records the world coordinates of everything drawn, and prints the bounding box of the drawing
   beside the declared view, with a suggested tighter view.

       node prereq/viz/tools/view_report.cjs            # all 2D pages
       node prereq/viz/tools/view_report.cjs 022 023    # pages whose file names start with these

   A graph drawn with plot.fn and no from/to spans the whole view and is not counted. Text counts by its anchor
   point only, so leave room for labels: the suggestion adds a margin of 12 percent on each side. */
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const ROOT = path.join(__dirname, '..'), PAGES = path.join(ROOT, 'pages');
const read = f => fs.readFileSync(path.join(ROOT, f), 'utf8');

function load(js) {
  let captured = null;
  const sandbox = { console, Math, JSON, performance: { now: () => 0 }, requestAnimationFrame: () => 0, devicePixelRatio: 1, document: undefined };
  sandbox.globalThis = sandbox; vm.createContext(sandbox);
  vm.runInContext(read('lib/mathx.js'), sandbox); vm.runInContext(read('lib/viz2d.js'), sandbox);
  sandbox.Viz.page = cfg => { captured = cfg; return {}; };
  sandbox.Viz3D = { VERSION: 'test', heightColor: () => [0, 0, 0] };
  vm.runInContext(fs.readFileSync(path.join(PAGES, js), 'utf8'), sandbox, { filename: js });
  return captured;
}
function measure(cfg) {
  const state = Object.assign({}, cfg.state || {}), view = Object.assign({ xmin: -5, xmax: 5, ymin: -3, ymax: 3 }, cfg.view || {});
  const box = { xmin: Infinity, xmax: -Infinity, ymin: Infinity, ymax: -Infinity };
  const see = (x, y) => { if (isFinite(x) && isFinite(y)) { box.xmin = Math.min(box.xmin, x); box.xmax = Math.max(box.xmax, x); box.ymin = Math.min(box.ymin, y); box.ymax = Math.max(box.ymax, y); } };
  const plot = {
    view, w: 1200, h: 800, ctx: new Proxy({}, { get: () => () => {} }),
    sx: x => x, sy: y => y, wx: x => x, wy: y => y, bounds: () => ({ xmin: view.xmin, xmax: view.xmax, ymin: view.ymin, ymax: view.ymax }),
    clear() { return plot; }, grid() { return plot; }, axes() { return plot; }, resize() {}, onDrag() {},
    setView(v) { Object.assign(view, v); return plot; },
    line(a, b, c, d) { see(a, b); see(c, d); return plot; }, arrow(a, b, c, d) { see(a, b); see(c, d); return plot; },
    path(pts) { pts.forEach(p => p && see(p[0], p[1])); return plot; },
    segments(segs) { segs.forEach(g => { see(g[0][0], g[0][1]); see(g[1][0], g[1][1]); }); return plot; },
    fn(f, o) { if (o && o.from !== undefined && o.to !== undefined) for (let i = 0; i <= 200; i++) { const x = o.from + (o.to - o.from) * i / 200, y = f(x); if (y >= view.ymin && y <= view.ymax) see(x, y); } return plot; },
    rect(x, y, w, h) { see(x, y); see(x + w, y + h); return plot; }, dot(x, y) { see(x, y); return plot; },
    circle(x, y, r) { see(x - r, y - r); see(x + r, y + r); return plot; }, text(s, x, y) { see(x, y); return plot; }
  };
  const api = { state, plot, scene: null, redraw() {}, goto() {}, set(v) { Object.assign(state, v); }, animate(t) { Object.assign(state, t); return Promise.resolve(); } };
  if (cfg.init) cfg.init(api);
  cfg.draw(plot, state, api);
  (cfg.steps || []).forEach(s => { if (s.enter) s.enter(api); cfg.draw(plot, state, api); });
  return { view, box };
}
const want = process.argv.slice(2), r1 = x => Math.round(x * 100) / 100;
for (const js of fs.readdirSync(PAGES).filter(f => f.endsWith('.js') && f !== 'manifest.js').sort()) {
  if (want.length && !want.some(w => js.startsWith(w))) continue;
  const cfg = load(js); if (!cfg || !cfg.draw) continue;
  const { view, box } = measure(cfg);
  const ux = (box.xmax - box.xmin) / (view.xmax - view.xmin), uy = (box.ymax - box.ymin) / (view.ymax - view.ymin);
  const mx = 0.12 * (box.xmax - box.xmin || 1), my = 0.12 * (box.ymax - box.ymin || 1);
  const inside = box.xmin >= view.xmin - 1e-9 && box.xmax <= view.xmax + 1e-9 && box.ymin >= view.ymin - 1e-9 && box.ymax <= view.ymax + 1e-9;
  console.log(js.padEnd(40) + ' uses ' + String(Math.round(ux * 100)).padStart(3) + '% x ' + String(Math.round(uy * 100)).padStart(3) + '%' + (view.equal ? ' equal' : '      ') + (inside ? '' : ' OUTSIDE') +
    '  view [' + [view.xmin, view.xmax, view.ymin, view.ymax].map(r1).join(', ') + ']  drawn [' + [box.xmin, box.xmax, box.ymin, box.ymax].map(r1).join(', ') + ']' +
    '  suggest { xmin: ' + r1(box.xmin - mx) + ', xmax: ' + r1(box.xmax + mx) + ', ymin: ' + r1(box.ymin - my) + ', ymax: ' + r1(box.ymax + my) + ' }');
}
