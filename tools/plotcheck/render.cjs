// Step 2 of the plot check: draw every figure saved by collect.py in Chromium (plotly.js from the installed
// plotly package), measure what is on it and write report.json + gallery/index.html (a contact sheet with the
// problems found under each plot). Exit code 1 when a plot has an error (the release is blocked).
//
//   node tools/plotcheck/render.cjs OUT_DIR PLOTLY_JS [--no-fail]
//
// Errors: title / legend / colour bar / axis title boxes that overlap, tick labels that collide, text over bars, text cut off at
// the figure's edge, plots with nothing drawn. Warnings: overlapping point labels, dots under 3 px, text under 8 px,
// several coloured series without a legend.
const { chromium } = require('playwright');
const fs = require('fs'); const path = require('path');

const [out, plotlyJs] = process.argv.slice(2);
const noFail = process.argv.includes('--no-fail');
const dir = path.join(out, 'json'), gal = path.join(out, 'gallery'), img = path.join(gal, 'img');
fs.mkdirSync(img, { recursive: true });

function measure() {
  const g = document.getElementById('g');
  const fr = g.getBoundingClientRect();
  const box = (el) => { const r = el.getBoundingClientRect(); return { x0: r.left - fr.left, y0: r.top - fr.top, x1: r.right - fr.left, y1: r.bottom - fr.top, w: r.width, h: r.height }; };
  const vis = (el) => { const r = el.getBoundingClientRect(); return r.width > 0.5 && r.height > 0.5 && getComputedStyle(el).visibility !== 'hidden' && getComputedStyle(el).opacity !== '0'; };
  const txt = (el) => (el.textContent || '').trim();
  const items = [];
  const add = (kind, el, name) => { if (el && vis(el) && (kind !== 'text' || txt(el))) items.push({ kind, name: name || txt(el).slice(0, 40), ...box(el) }); };
  g.querySelectorAll('.g-gtitle text').forEach(e => add('title', e));
  g.querySelectorAll('.legend').forEach(e => add('legend', e.querySelector('.bg') || e, 'legend'));
  g.querySelectorAll('.colorbar').forEach((e, i) => add('colorbar', e, 'colour bar ' + (i + 1)));
  g.querySelectorAll('[class^="g-x"] text, [class^="g-y"] text').forEach(e => { if (/title/.test(e.getAttribute('class') || '')) add('axistitle', e); });
  const ann = [...g.querySelectorAll('.annotation-text-g text, .annotation text')].filter(vis).filter(e => txt(e));
  const ticks = {};
  g.querySelectorAll('.xtick text, .ytick text').forEach(e => {
    if (!vis(e) || !txt(e)) return;
    const layer = e.closest('[class*="axislayer"]'); const ax = (layer ? layer.getAttribute('class') : '') + (e.closest('.xtick') ? 'x' : 'y');
    const sub = e.closest('.subplot'); const key = (sub ? sub.getAttribute('class') : '') + '|' + ax;
    const tr = e.getAttribute('transform') || ''; const rm = tr.match(/rotate\((-?[\d.]+)/);
    const fs = parseFloat(getComputedStyle(e).fontSize) || 12;
    (ticks[key] = ticks[key] || []).push({ name: txt(e), ang: rm ? parseFloat(rm[1]) : 0, fs, x: !!e.closest('.xtick'), ...box(e) });
  });
  const allText = [...g.querySelectorAll('text')].filter(vis).filter(e => txt(e));
  const fonts = allText.map(e => parseFloat(getComputedStyle(e).fontSize) || 12);
  // line-shaped markers (e.g. 'line-ns' barcode ticks) are 0 px wide: one visible side is enough
  const points = [...g.querySelectorAll('.scatterlayer .point, .scatterlayer path.point')].filter(e => { const r = e.getBoundingClientRect(); return (r.width > 0.5 || r.height > 0.5) && getComputedStyle(e).visibility !== 'hidden'; });
  const lines = [...g.querySelectorAll('.scatterlayer .js-line, .scatterlayer path.js-fill')].filter(e => { const r = e.getBoundingClientRect(); return r.width > 1 || r.height > 1; });
  const bars = [...g.querySelectorAll('.barlayer .point path, .boxlayer path, .violinlayer path')].filter(e => { const r = e.getBoundingClientRect(); return r.width > 0.5 && r.height > 0.5; });
  const barBoxes = [...g.querySelectorAll('.barlayer .point path')].filter(vis).map(box);
  const dots = points.map(box);
  const words = [...g.querySelectorAll('.scatterlayer .textpoint text')].filter(vis).filter(e => txt(e));
  const gl = g.querySelectorAll('.gl-container canvas, canvas.gl-canvas').length ? 1 : 0;
  const other = gl + g.querySelectorAll('.hm image, .heatmaplayer image, .contourlayer path, .sankey .sankey-link, .pielayer path, .funnelarea path, .scatterlayer .textpoint, .shapelayer path').length;
  const tiny = points.filter(e => { const r = e.getBoundingClientRect(); return r.width < 3 && r.height < 3 && r.width > 0.5; }).length;
  return { W: fr.width, H: fr.height, items, ann: ann.map(e => ({ name: txt(e).slice(0, 30), ...box(e) })), ticks,
           minFont: fonts.length ? Math.min(...fonts) : 12, marks: points.length + lines.length + bars.length + other,
           points: points.length, tiny, barBoxes, dots, words: words.map(e => ({ name: txt(e).slice(0, 30), ...box(e) })) };
}

const inter = (a, b) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));

function judge(m, fig) {
  const err = [], warn = [];
  const its = m.items;
  const big = its.filter(i => ['title', 'legend', 'colorbar', 'axistitle'].includes(i.kind));
  for (let i = 0; i < big.length; i++) for (let j = i + 1; j < big.length; j++) {
    const a = big[i], b = big[j]; const o = inter(a, b);
    if (o > 6 && o > 0.04 * Math.min(a.w * a.h, b.w * b.h)) err.push(`${a.kind} "${a.name}" overlaps ${b.kind} "${b.name}"`);
  }
  for (const i of [...its, ...m.ann]) {
    if (i.x0 < -2 || i.y0 < -2 || i.x1 > m.W + 2 || i.y1 > m.H + 2) err.push(`"${i.name}" is cut off at the edge`);
  }
  for (const [k, ts] of Object.entries(m.ticks)) {
    let hits = 0, ex = '';
    for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) {
      const a = ts[i], c = ts[j];
      let clash;
      if (a.ang && Math.abs(a.ang) > 5) {  // rotated labels: distance across the text direction vs the line height
        // compare where the texts end at the axis, not their middles: a short and a long label start apart
        const end = (t) => (a.x ? (Math.abs(a.ang) > 80 ? (t.x0 + t.x1) / 2 : a.ang < 0 ? t.x1 : t.x0) : (t.y0 + t.y1) / 2);
        const d = Math.abs(end(a) - end(c));
        const across = d * Math.abs(Math.sin(a.ang * Math.PI / 180));
        clash = inter(a, c) > 2 && across < 0.85 * Math.min(a.fs, c.fs);
      } else {
        const o = inter(a, c); clash = o > 2 && o > 0.1 * Math.min(a.w * a.h, c.w * c.h);
      }
      if (clash) { hits++; ex = ex || `${a.name} / ${c.name}`; }
    }
    if (hits) err.push(`${hits} tick label pair(s) collide (${ex})`);
  }
  let ah = 0, aex = '';
  for (let i = 0; i < m.ann.length; i++) for (let j = i + 1; j < m.ann.length; j++) {
    const a = m.ann[i], b = m.ann[j]; const o = inter(a, b);
    if (o > 4 && o > 0.2 * Math.min(a.w * a.h, b.w * b.h)) { ah++; aex = aex || `${a.name} / ${b.name}`; }
  }
  for (const a of m.ann) for (const b of its.filter(i => ['title', 'legend', 'colorbar'].includes(i.kind))) {
    if (inter(a, b) > 6) { err.push(`label "${a.name}" sits on the ${b.kind}`); break; }
  }
  if (ah) warn.push(`${ah} pair(s) of labels overlap (${aex})`);
  // text written over the data: any label over a bar, a note over two or more dots
  for (const a of [...m.ann, ...m.words]) {
    const area = Math.max(a.w * a.h, 1);
    if (m.barBoxes.some(b => inter(a, b) > 0.12 * area)) err.push(`label "${a.name}" is written over a bar`);
  }
  for (const a of m.ann) {
    const under = m.dots.filter(d => { const x = (d.x0 + d.x1) / 2, y = (d.y0 + d.y1) / 2; return x > a.x0 + 1 && x < a.x1 - 1 && y > a.y0 + 2 && y < a.y1 - 2; }).length;
    if (under >= 2) warn.push(`label "${a.name}" is written over ${under} dots`);
  }
  if (!m.marks) err.push('nothing is drawn (empty plot)');
  if (m.points > 20 && m.tiny > 0.5 * m.points) warn.push(`dots under 3 px (${m.tiny} of ${m.points})`);
  if (m.minFont < 8) warn.push(`text smaller than 8 px (${m.minFont.toFixed(1)} px)`);
  const named = (fig.data || []).filter(t => t.name && t.showlegend !== false && (t.type || 'scatter') !== 'heatmap');
  if (named.length >= 2 && fig.layout && fig.layout.showlegend === false && !its.some(i => i.kind === 'colorbar'))
    warn.push('several named series but no legend');
  return { err: [...new Set(err)], warn };
}

(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1100, height: 800 }, deviceScaleFactor: 1 });
  await p.setContent(`<html><head><script>${fs.readFileSync(plotlyJs, 'utf8')}</script></head><body style="margin:0;background:white"><div id="g" style="width:1100px"></div></body></html>`);
  const rep = [];
  for (const f of fs.readdirSync(dir).filter(x => x.endsWith('.json')).sort()) {
    const fig = JSON.parse(fs.readFileSync(path.join(dir, f)));
    const meta = fig._check || {}; delete fig._check;
    const png = f.replace('.json', '.png');
    let m, res;
    try {
      m = await p.evaluate(async ([fig, measureSrc, width]) => {
        const g = document.getElementById('g'); Plotly.purge(g);
        const h = (fig.layout && fig.layout.height) || 450; g.style.height = h + 'px'; g.style.width = width + 'px';
        fig.layout = fig.layout || {}; delete fig.layout.width;
        await Plotly.newPlot(g, fig.data, fig.layout, { staticPlot: true });
        await new Promise(r => setTimeout(r, 120));  // automargin redraws once more: measure the final layout
        return eval('(' + measureSrc + ')')();
      }, [fig, measure.toString(), meta.width || 1100]);
      await p.waitForTimeout(60);
      await p.locator('#g').screenshot({ path: path.join(img, png) });
      res = judge(m, fig);
    } catch (e) { res = { err: ['could not be drawn: ' + String(e).slice(0, 160)], warn: [] }; }
    for (const x of meta.export_err || []) res.err.push('export: ' + x);
    rep.push({ file: f, png, ...meta, ...res });
    if (res.err.length) console.log('ERROR', f, res.err.join('; '));
  }
  await b.close();
  fs.writeFileSync(path.join(out, 'report.json'), JSON.stringify(rep, null, 1));
  const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const nE = rep.filter(r => r.err.length).length, nW = rep.filter(r => r.warn.length).length;
  const cards = rep.map(r => `<div class="c ${r.err.length ? 'e' : r.warn.length ? 'w' : ''}"><div class="h"><b>${esc(r.title || r.file)}</b><span>${esc((r.assay || '') + ' · ' + (r.page || '') + ' · ' + (r.key || ''))}</span></div><a href="img/${r.png}"><img loading="lazy" src="img/${r.png}"></a>${r.export ? `<details><summary>export</summary><img loading="lazy" src="export/${r.export}"></details>` : ''}${r.err.map(x => `<div class="er">✖ ${esc(x)}</div>`).join('')}${r.warn.map(x => `<div class="wr">▲ ${esc(x)}</div>`).join('')}</div>`).join('\n');
  fs.writeFileSync(path.join(gal, 'index.html'), `<!doctype html><meta charset="utf-8"><title>IBlabSeq plot gallery</title><style>
body{font:14px system-ui,sans-serif;margin:16px;background:#f4f4f5;color:#1c1c1e}h1{font-size:20px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
.c{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}.c.e{border:2px solid #d64545}.c.w{border-color:#e0a100}.h{display:flex;justify-content:space-between;gap:8px;margin-bottom:4px}.h span{color:#777;font-size:12px}
img{width:100%;border:1px solid #eee}.er{color:#b00020;font-size:13px}.wr{color:#8a6100;font-size:13px}label{margin-right:12px}</style>
<h1>IBlabSeq plot gallery: ${rep.length} plots, ${nE} with errors, ${nW} with warnings</h1>
<p><label><input type="checkbox" onchange="document.querySelectorAll('.c:not(.e):not(.w)').forEach(c=>c.style.display=this.checked?'none':'')"> only plots with problems</label></p>
<div class="g">${cards}</div>`);
  console.log(`${rep.length} plots, ${nE} with errors, ${nW} with warnings -> ${path.join(gal, 'index.html')}`);
  process.exit(nE && !noFail ? 1 : 0);
})();
