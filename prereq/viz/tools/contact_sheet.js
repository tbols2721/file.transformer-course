/* contact_sheet.js: a tool for checking a page by eye. It walks through every step of the page it is loaded
   into and lays the finished picture of each step out in one grid, so that one look (or one screenshot) shows
   the whole walk. Open the page with ?still=1 (no motion), then run in the browser's console:

       var s = document.createElement('script'); s.src = '../tools/contact_sheet.js'; document.body.appendChild(s);

   window.__sheet is a promise of the list of step titles with the read-outs at each step.
   The text labels of a 3D picture are not part of its canvas and do not appear in the grid. */
window.__sheet = (async function () {
  'use strict';
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const next = document.querySelector('.viz-nav .primary'), back = document.querySelector('.viz-nav button:not(.primary)');
  const canvas = document.querySelector('#stage') || document.querySelector('#stage3d canvas');
  const n = parseInt(document.querySelector('.viz-nav .count').textContent.split('of')[1], 10);
  const shots = [], info = [];
  for (let i = 0; i < n; i++) { back.click(); await sleep(20); }           // start from step 1 wherever the page is
  for (let i = 0; i < n; i++) {
    if (i) next.click();
    await sleep(320);
    const c = document.createElement('canvas'); c.width = 560; c.height = Math.round(560 * canvas.height / canvas.width);
    c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height); shots.push(c);
    info.push(document.querySelector('.viz-step-title').textContent + ' :: ' + document.querySelector('#readouts').innerText.replace(/\n/g, ' '));
  }
  const box = document.createElement('div'); box.id = 'sheet';
  box.style.cssText = 'position:fixed;inset:0;z-index:99;background:#0f1218;display:grid;gap:4px;padding:4px;overflow:auto;align-content:start;' +
    'grid-template-columns:repeat(' + (n > 6 ? 4 : 3) + ',1fr)';
  shots.forEach((c, i) => {
    const cell = document.createElement('div'), label = document.createElement('span');
    cell.style.cssText = 'position:relative'; c.style.cssText = 'width:100%;display:block;border:1px solid #333';
    label.textContent = String(i + 1); label.style.cssText = 'position:absolute;left:5px;top:2px;color:#f2cc60;font:bold 15px sans-serif';
    cell.appendChild(c); cell.appendChild(label); box.appendChild(cell);
  });
  box.addEventListener('dblclick', () => box.remove());                    // double-click the grid to return to the page
  document.body.appendChild(box);
  return info;
})();
