// Figure 3: layer-wise AUROC of single-layer probes, drawn from the result files.
// A shared playhead moves through both models from shallow to deep layers. The strip
// under each plot shows the same values as color and doubles as legend and readout.
(() => {
  'use strict';
  const root = document.getElementById('layerwiseChart'), DATA = window.LAYERWISE_DATA;
  if (!root || !DATA || !window.LoWSP) return;
  const { player, clamp, smooth, outBack, lerp, seg, onWidth, svgEl } = window.LoWSP;
  const SERIES = [['VidHalluc', '#2a6fdb'], ['VideoHallucer', '#d1502b'], ['VidHal', '#0c8a78'], ['ELV-Halluc', '#8b5cc0'], ['EventHallusion', '#b07a10']];
  const LO = 50, HI = 100, TOP = 5;
  const T = { best: 6.2, end: 9 };
  const chapters = [
    { name: 'Probe every layer', start: 0, text: 'A separate probe is fitted on every decoder layer. The playhead moves from the first layer to the last one, and the strip below each plot colors every layer by its AUROC.' },
    { name: 'Five best layers', start: T.best, text: 'Outlined cells and dots mark the five layers with the highest AUROC on each benchmark. Where the curves rise clearly, these layers lie in the middle-to-late part of the network.' }
  ];
  const hidden = new Set(); let focus = null, probe = null, panels = [];
  const host = root.querySelector('.lw-panels');
  const models = Object.entries(DATA).map(([name, { L, series }]) => {
    const box = document.createElement('div'); box.className = 'lw-panel'; host.append(box);
    const rank = {}; SERIES.forEach(([k]) => { rank[k] = series[k].map((v, i) => [v[0], i]).sort((a, b) => b[0] - a[0]).slice(0, TOP).map(v => v[1]); });
    return { name, L, series, box, rank };
  });

  function build(m, W) {
    const ml = 113, mr = 44, mt = 34, ph = W < 420 ? 200 : 236, rh = 17, rg = 4, sy = mt + ph + 14, H = sy + 5 * (rh + rg) + 42;
    const pw = W - ml - mr, cell = pw / m.L;
    const X = i => ml + (i + .5) * cell, Y = v => mt + (1 - (clamp(v, LO, HI) - LO) / (HI - LO)) * ph;
    m.box.textContent = '';
    const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'group', 'aria-label': `Layer-wise AUROC of ${m.name} on five benchmarks` }, m.box);
    const text = (p, x, y, s, cls) => { const n = svgEl('text', { x, y, class: cls }, p); n.textContent = s; return n; };
    text(svg, ml, 16, m.name, 'lw-title');
    const state = text(svg, W, 16, '', 'lw-state');
    for (let v = LO; v <= HI; v += 10) { svgEl('line', { x1: ml, x2: ml + pw, y1: Y(v), y2: Y(v), class: v === LO ? 'lw-base' : 'lw-grid' }, svg); text(svg, ml - 9, Y(v) + 4, v, 'lw-tick lw-end'); }
    const yl = text(svg, 0, 0, 'AUROC (%)', 'lw-axis'); yl.setAttribute('transform', `translate(${ml - 46} ${mt + ph / 2}) rotate(-90)`);
    const id = 'lwc' + m.L, clip = svgEl('rect', { x: ml, y: 0, width: 0, height: H }, svgEl('clipPath', { id }, svgEl('defs', {}, svg)));
    const plot = svgEl('g', { 'clip-path': `url(#${id})` }, svg), top = svgEl('g', {}, svg);
    const items = SERIES.map(([key, color], k) => {
      const d = m.series[key], y = sy + k * (rh + rg);
      const pt = (i, v) => `${X(i).toFixed(1)} ${Y(v).toFixed(1)}`;
      const band = svgEl('path', { d: 'M' + d.map((v, i) => pt(i, v[0] + v[1])).join('L') + 'L' + d.map((v, i) => pt(i, v[0] - v[1])).reverse().join('L') + 'Z', fill: color, class: 'lw-band' }, plot);
      const line = svgEl('path', { d: 'M' + d.map((v, i) => pt(i, v[0])).join('L'), stroke: color, class: 'lw-line' }, plot);
      const dots = m.rank[key].map(i => svgEl('circle', { cx: X(i), cy: Y(d[i][0]), fill: color, class: 'lw-dot' }, top));
      const headDot = svgEl('circle', { r: 4.6, fill: color, class: 'lw-dot' }, top);
      const row = svgEl('g', { class: 'lw-row', role: 'button', tabindex: 0, 'aria-pressed': 'true', 'aria-label': `${key}, show or hide` }, svg);
      svgEl('rect', { x: 0, y: y - rg / 2, width: W, height: rh + rg, fill: 'transparent' }, row);
      svgEl('circle', { cx: 5, cy: y + rh / 2, r: 4.5, fill: color }, row);
      text(row, 14, y + rh / 2 + 4.2, key, 'lw-name');
      svgEl('rect', { x: ml, y, width: pw, height: rh, rx: 2, fill: '#f4f6f8' }, row);
      const cells = svgEl('g', { 'clip-path': `url(#${id})` }, row), gapx = cell > 8 ? 1 : .5;
      d.forEach((v, i) => svgEl('rect', { x: (ml + i * cell).toFixed(2), y, width: (cell - gapx).toFixed(2), height: rh, fill: color, 'fill-opacity': (.05 + .95 * Math.pow(clamp((v[0] - LO) / (HI - LO)), 1.15)).toFixed(3) }, cells));
      const best = m.rank[key].map(i => svgEl('rect', { x: (ml + i * cell - gapx / 2).toFixed(2), y: y - .5, width: cell.toFixed(2), height: rh + 1, rx: 1.5, class: 'lw-pick' }, row));
      const val = text(row, W, y + rh / 2 + 4.2, '', 'lw-val');
      const flip = () => { hidden.has(key) ? hidden.delete(key) : hidden.add(key); tl.redraw(); };
      row.addEventListener('click', flip);
      row.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); flip(); } });
      const over = v => () => { focus = v; tl.redraw(); };
      row.addEventListener('pointerenter', over(key)); row.addEventListener('pointerleave', over(null));
      row.addEventListener('focus', over(key)); row.addEventListener('blur', over(null));
      return { key, d, band, line, dots, headDot, row, best, val };
    });
    const fy = sy + 5 * (rh + rg) + 12;
    [1, m.L / 4, m.L / 2, 3 * m.L / 4, m.L].forEach(l => text(svg, X(l - 1), fy, l, 'lw-tick lw-mid'));
    text(svg, ml + pw / 2, fy + 20, 'Decoder layer', 'lw-axis');
    const ph1 = svgEl('line', { y1: mt, y2: sy + 5 * (rh + rg) - rg, class: 'lw-head' }, svg);
    const hit = svgEl('rect', { x: ml, y: mt, width: pw, height: ph + 8, class: 'lw-hit' }, svg);
    const move = e => { if (tl.playing || tl.time < T.best - 1) return; const r = svg.getBoundingClientRect(); probe = clamp(((e.clientX - r.left) * W / r.width - ml) / pw); tl.redraw(); };
    hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
    hit.addEventListener('pointerleave', () => { probe = null; tl.redraw(); });
    return { m, ml, pw, cell, X, Y, clip, items, state, ph1 };
  }

  const cls = (n, c, on) => n.classList.toggle(c, on), put = (n, s) => { if (n.textContent !== s) n.textContent = s; };
  function draw(t) {
    const run = smooth(seg(t, .2, T.best - .7)), sweeping = t < T.best - .7;
    for (const p of panels) {
      const { m, ml, pw, X, Y } = p, L = m.L;
      const f = probe !== null ? probe : run, i = clamp(Math.floor(f * L), 0, L - 1), live = probe !== null || (sweeping && t > .2);
      p.clip.setAttribute('width', (run * pw).toFixed(1));
      p.ph1.style.opacity = live ? 1 : 0;
      const hx = probe !== null ? X(i) : ml + run * pw; p.ph1.setAttribute('x1', hx); p.ph1.setAttribute('x2', hx);
      put(p.state, live ? `layer ${i + 1} of ${L}` : t <= .2 ? `${L} layers` : 'best layer');
      p.items.forEach((it, k) => {
        const off = hidden.has(it.key), dim = !off && focus && focus !== it.key;
        [it.band, it.line, it.row, it.headDot, ...it.dots].forEach(n => { cls(n, 'off', off); cls(n, 'dim', !!dim); });
        it.row.setAttribute('aria-pressed', String(!off));
        const u = clamp(run * L - .5, 0, L - 1), j = Math.min(L - 2, Math.floor(u));
        const v = probe !== null ? it.d[i][0] : lerp(it.d[j][0], it.d[j + 1][0], u - j);
        it.headDot.setAttribute('cx', probe !== null ? X(i) : X(u)); it.headDot.setAttribute('cy', Y(v)); it.headDot.style.opacity = live ? '' : 0;
        const b = m.rank[it.key][0];
        put(it.val, t <= .2 && probe === null ? '' : live ? it.d[i][0].toFixed(1) : it.d[b][0].toFixed(1));
        it.dots.forEach((n, r) => n.setAttribute('r', (3.1 * outBack(seg(t, T.best + .15 + k * .22 + r * .07, T.best + .5 + k * .22 + r * .07))).toFixed(2)));
        it.best.forEach((n, r) => { n.style.opacity = seg(t, T.best + .15 + k * .22 + r * .07, T.best + .4 + k * .22 + r * .07); });
      });
    }
  }
  onWidth(host, () => { panels = models.map(m => build(m, Math.round(m.box.clientWidth))); if (tl) tl.redraw(); });
  var tl = player({ root, bar: document.getElementById('layerBar'), caption: document.getElementById('layerCaption'), chapters, end: T.end, loop: false, draw });
})();
