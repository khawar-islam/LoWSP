// From hidden states to the hallucination direction, on a small synthetic cloud.
// Everything drawn is computed from the points: the principal axes come from an
// eigendecomposition, the boundary from logistic regression on the standardized
// scores, and the arrow is d = P^T (w / s), the mapping used in the paper.
(() => {
  'use strict';
  const host = document.getElementById('spaceFig');
  if (!host || !window.LoWSP) return;
  const { player, track, clamp, smooth, outCubic, lerp, seg, rng, onWidth } = window.LoWSP;
  const canvas = host.querySelector('canvas'), ctx = canvas.getContext('2d');
  const INK = '#2b2f36', MUTED = '#6b7280', GRAY = '#7c8696', FALSE = '#d1502b', TRUE = '#0c8a78', BLUE = '#2a6fdb', DIR = '#173f8a';

  /* ---------- synthetic hidden states ---------- */
  const rand = rng(4177);
  const normal = () => { let v; do v = Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand()); while (Math.abs(v) > 2.1); return v; };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = a => { const n = Math.hypot(...a); return a.map(v => v / n); };
  const e1 = unit([.82, .30, .49]), e3 = unit(cross(e1, [.1, .95, -.2])), e2 = cross(e3, e1);
  const pts = Array.from({ length: 150 }, () => {
    const a = 1.18 * normal(), b = .74 * normal(), c = .30 * normal();
    const label = rand() < 1 / (1 + Math.exp(-(1.9 * a + 3.3 * b))) ? 1 : 0;
    return { x: [0, 1, 2].map(i => a * e1[i] + b * e2[i] + c * e3[i]), label };
  });
  const mu = [0, 1, 2].map(i => pts.reduce((s, p) => s + p.x[i], 0) / pts.length);
  pts.forEach(p => { p.x = p.x.map((v, i) => v - mu[i]); });

  /* ---------- PCA by power iteration with deflation ---------- */
  const C = [0, 1, 2].map(i => [0, 1, 2].map(j => pts.reduce((s, p) => s + p.x[i] * p.x[j], 0) / pts.length));
  const P = [], lam = [];
  for (let k = 0; k < 2; k++) {
    let v = unit([1, .4, .7]);
    for (let it = 0; it < 400; it++) { v = C.map(r => dot(r, v)); P.forEach(q => { const s = dot(q, v); v = v.map((c, i) => c - s * q[i]); }); v = unit(v); }
    P.push(v); lam.push(dot(v, C.map(r => dot(r, v))));
  }
  P.push(cross(P[0], P[1])); lam.push(C[0][0] + C[1][1] + C[2][2] - lam[0] - lam[1]);
  pts.forEach(p => { p.z = P.map(q => dot(q, p.x)); });
  const sd = lam.map(Math.sqrt);

  /* ---------- logistic probe on standardized scores, every step kept ---------- */
  const path = []; {
    let w = [-1.1, .75], b = .5;
    for (let it = 0; it <= 420; it++) {
      path.push([w[0], w[1], b]);
      let g0 = 0, g1 = 0, gb = 0;
      for (const p of pts) {
        const u = p.z[0] / sd[0], v = p.z[1] / sd[1], r = p.label - 1 / (1 + Math.exp(-(w[0] * u + w[1] * v + b)));
        g0 += r * u; g1 += r * v; gb += r;
      }
      const n = pts.length; w = [w[0] + .12 * (g0 / n - .004 * w[0]), w[1] + .12 * (g1 / n - .004 * w[1])]; b += .12 * gb / n;
    }
  }
  const probeAt = u => { const f = clamp(u) * (path.length - 1), i = Math.min(path.length - 2, Math.floor(f)); return path[i].map((v, k) => lerp(v, path[i + 1][k], f - i)); };
  const dirOf = q => [q[0] / sd[0], q[1] / sd[1]];                  // w / s, in PC coordinates

  /* ---------- timeline and camera (turn about the plane normal, then tilt) ---------- */
  const T = { fit: 4.2, project: 9.4, probe: 14.4, back: 20.4, end: 27 };
  const chapters = [
    { name: 'Hidden states', start: 0, text: 'Each dot is one question. It is the hidden state of the last prompt token, read before the first answer token is generated. The real space has thousands of dimensions, and three are drawn here.' },
    { name: 'Fit PCA', start: T.fit, text: 'PCA finds the directions along which the hidden states vary most, without using any labels. Two components span the plane that is kept here, and the third is dropped.' },
    { name: 'Project', start: T.project, text: 'Every hidden state drops onto that plane and keeps only its principal scores. Each score is then divided by its standard deviation s.' },
    { name: 'Fit probe', start: T.probe, text: 'Now the labels are used. Logistic regression learns the coefficients w and turns the boundary until it separates false affirmations from true affirmations, and the two score distributions move apart.' },
    { name: 'Recover d', start: T.back, text: 'The coefficients w are mapped back through the scaler s and the PCA matrix P. The result is one direction d in the original space, and LoWSP scores every output matrix along it.' }
  ];
  const turn = track([[0, -1.25], [T.fit, -.86], [T.project, -.42], [T.project + 1.9, -.26], [T.project + 4.3, 0], [T.back + .2, 0], [T.back + 2.2, .5], [T.end, .98]]);
  const tilt = track([[0, 1.06], [T.fit, 1.13], [T.project + 1.9, 1.16], [T.project + 4.3, 0], [T.back + .2, 0], [T.back + 2.2, 1.02], [T.end, 1.08]]);
  let user = { turn: 0, tilt: 0 };

  let V = null;
  function size(w) {
    const narrow = w < 640, h = narrow ? 560 : 420, dpr = Math.min(3, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    canvas.style.height = h + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    V = narrow ? { w, h, cx: w / 2, cy: 180, k: Math.min(w / 6.5, 58), px: 8, py: 384, pw: w - 16, ph: 150, narrow }
      : { w, h, cx: w * .335, cy: 208, k: Math.min(w * .66 / 6.6, 88), px: w * .69, py: 96, pw: w * .295, ph: 230, narrow };
  }

  const mono = (s, a) => `${s} ${a}px "Noto Sans",system-ui,sans-serif`, math = a => `italic 500 ${a}px "Spectral","LoWSP Math",Georgia,serif`;
  const rgba = (h, a) => `rgba(${parseInt(h.slice(1, 3), 16)},${parseInt(h.slice(3, 5), 16)},${parseInt(h.slice(5), 16)},${a})`;
  const blend = (a, b, k) => { const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), u = p(a), v = p(b); return `rgb(${u.map((c, i) => Math.round(lerp(c, v[i], k)))})`; };
  function halo(s, x, y, color, font, align = 'center') {
    ctx.font = font; ctx.textAlign = align; ctx.lineJoin = 'round'; ctx.lineWidth = 4; ctx.strokeStyle = 'rgba(255,255,255,.92)'; ctx.strokeText(s, x, y); ctx.fillStyle = color; ctx.fillText(s, x, y);
  }
  const plain = (s, x, y, color, font, align = 'left') => { ctx.font = font; ctx.textAlign = align; ctx.fillStyle = color; ctx.fillText(s, x, y); };

  function draw(t) {
    if (!V) return;
    const a = turn(t) + user.turn, b = clamp(tilt(t) + user.tilt, -.2, 1.45);
    const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    const cam = q => {                                             // PC coordinates to screen
      const x = q[0] * ca - q[1] * sa, y = q[0] * sa + q[1] * ca, z = q[2];
      const up = y * cb + z * sb, near = -y * sb + z * cb, f = 9 / (9 - near);
      return [V.cx + x * f * V.k, V.cy - up * f * V.k, near, f];
    };
    const line = (p, q) => { const u = cam(p), v = cam(q); ctx.beginPath(); ctx.moveTo(u[0], u[1]); ctx.lineTo(v[0], v[1]); ctx.stroke(); };
    ctx.clearRect(0, 0, V.w, V.h); ctx.globalAlpha = 1; ctx.setLineDash([]); ctx.lineCap = 'round';

    const plane = smooth(seg(t, T.fit + 1.9, T.fit + 3));
    const fall = smooth(seg(t, T.project + .2, T.project + 2.1)), lift = smooth(seg(t, T.back + .5, T.back + 2.3)), flat = fall * (1 - lift);
    const labels = seg(t, T.probe, T.probe + .8), learn = seg(t, T.probe + .9, T.back - .7), arrow = outCubic(seg(t, T.back + 1.7, T.back + 3));
    const q = probeAt(learn * learn * (2 - learn)), n = dirOf(q), nn = Math.hypot(n[0], n[1]), dir = [n[0] / nn, n[1] / nn, 0], off = -q[2] / nn;
    const bound = seg(t, T.probe + .5, T.probe + 1);

    // original axes of the hidden space
    const ax = (1 - .85 * plane) * (1 - flat) + .5 * lift;
    if (ax > .02) {
      [0, 1, 2].forEach(i => {
        ctx.globalAlpha = clamp(ax); ctx.strokeStyle = '#b4bdc9'; ctx.lineWidth = 1.2;
        const e = P.map(r => r[i] * 2.3); line(e.map(v => -v * .8), e);
        const s = cam(e.map(v => v * 1.07)); halo('h', s[0], s[1] + 4, '#8a93a1', math(15)); halo(String(i + 1), s[0] + 7, s[1] + 8, '#8a93a1', math(10));
      });
    }

    // principal plane with its grid
    const PX = 2.9, PY = 1.8;
    if (plane > 0) {
      const g = outCubic(plane), X = PX * g, Y = PY * g;
      const quad = [[-X, -Y, 0], [X, -Y, 0], [X, Y, 0], [-X, Y, 0]];
      const poly = (ps, fill) => { if (ps.length < 3) return; ctx.beginPath(); ps.forEach((p, i) => { const s = cam(p); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); }); ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); };
      ctx.globalAlpha = plane; poly(quad, rgba(BLUE, .06));
      if (bound > 0) {                                             // the two sides of the probe
        const side = sg => { const out = []; quad.forEach((p, i) => { const r = quad[(i + 1) % 4], u = sg * (p[0] * dir[0] + p[1] * dir[1] - off), v = sg * (r[0] * dir[0] + r[1] * dir[1] - off); if (u >= 0) out.push(p); if (u * v < 0) out.push([lerp(p[0], r[0], u / (u - v)), lerp(p[1], r[1], u / (u - v)), 0]); }); return out; };
        ctx.globalAlpha = bound; poly(side(1), rgba(FALSE, .1)); poly(side(-1), rgba(TRUE, .1));
      }
      ctx.globalAlpha = plane; ctx.strokeStyle = rgba(BLUE, .13); ctx.lineWidth = 1;
      for (let x = -2.9; x <= 2.91; x += .58) if (Math.abs(x) <= X + .01) line([x, -Y, 0], [x, Y, 0]);
      for (let y = -1.8; y <= 1.81; y += .6) if (Math.abs(y) <= Y + .01) line([-X, y, 0], [X, y, 0]);
    }

    // principal axes, scaled by the spread along each of them
    const fits = [seg(t, T.fit + .2, T.fit + 1.4), seg(t, T.fit + 1, T.fit + 2.1), seg(t, T.fit + 2.2, T.fit + 3.1)];
    const axes = () => fits.forEach((f, i) => {
      const o = (i === 2 ? (1 - fall) * .9 : 1 - .55 * bound) * clamp(f * 4); if (o <= .01) return;
      const l = 2.35 * sd[i] * outCubic(f), e = [0, 0, 0]; e[i] = l;
      ctx.globalAlpha = o; ctx.strokeStyle = i === 2 ? '#8a93a1' : BLUE; ctx.lineWidth = i === 2 ? 1.6 : 2.6; ctx.setLineDash(i === 2 ? [4, 4] : []);
      line(e.map(v => -v), e); ctx.setLineDash([]);
      const s = cam(e.map(v => v * 1.1)); if (f > .55) halo(i === 2 ? 'PC3 dropped' : 'PC' + (i + 1), s[0], s[1] + (i === 2 ? -6 : 4), i === 2 ? MUTED : '#1f56ad', mono(700, 12.5));
    });

    // drop lines and points, far to near
    const thread = clamp(fall * 6) * clamp((1 - fall) * 5) + clamp(lift * 5) * clamp((1 - lift) * 4);
    const cloud = pts.map((p, i) => { const own = 1 - smooth(clamp(flat * 1.35 - (i % 15) / 15 * .35)); return { p, s: cam([p.z[0], p.z[1], p.z[2] * own]), i }; }).sort((u, v) => u.s[2] - v.s[2]);
    if (thread > .02) { ctx.globalAlpha = .45 * thread; ctx.strokeStyle = '#9aa4b2'; ctx.lineWidth = 1; pts.forEach(p => line(p.z, [p.z[0], p.z[1], 0])); }
    axes();
    for (const { p, s, i } of cloud) {
      const born = outCubic(seg(t, .1 + (i % 50) * .02, .6 + (i % 50) * .02)), r = 4.1 * s[3] * born * (V.narrow ? .86 : 1);
      ctx.globalAlpha = clamp(.62 + .16 * s[2]) * born;
      ctx.fillStyle = labels ? blend(GRAY, p.label ? FALSE : TRUE, labels) : GRAY; ctx.strokeStyle = '#fff'; ctx.lineWidth = 1;
      ctx.beginPath();
      if (p.label && labels > .5) { const k = r * 1.28; ctx.moveTo(s[0], s[1] - k); ctx.lineTo(s[0] + k * .95, s[1] + k * .72); ctx.lineTo(s[0] - k * .95, s[1] + k * .72); ctx.closePath(); } else ctx.arc(s[0], s[1], r, 0, 7);
      ctx.fill(); ctx.stroke();
    }

    // probe boundary and recovered direction
    if (bound > 0) {
      const m = [dir[0] * off, dir[1] * off, 0], u = [-dir[1], dir[0], 0], l = 2.15;
      ctx.globalAlpha = bound * (1 - .45 * arrow); ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.setLineDash([7, 5]);
      line([m[0] - u[0] * l, m[1] - u[1] * l, 0], [m[0] + u[0] * l, m[1] + u[1] * l, 0]); ctx.setLineDash([]);
      if (arrow < .4) { const s = cam([m[0] + u[0] * l * 1.13, m[1] + u[1] * l * 1.13, 0]); ctx.globalAlpha = bound * (1 - arrow * 2.5); halo('probe boundary', clamp(s[0], 56, V.w - 56), clamp(s[1], 16, V.cy + 190), INK, mono(600, 12.5)); }
    }
    if (arrow > 0) {
      const tip = dir.map(v => v * 2.3 * arrow), s = cam([0, 0, 0]), e = cam(tip), an = Math.atan2(e[1] - s[1], e[0] - s[0]);
      ctx.globalAlpha = 1; ctx.strokeStyle = '#fff'; ctx.lineWidth = 8; line([0, 0, 0], tip); ctx.strokeStyle = DIR; ctx.lineWidth = 4; line([0, 0, 0], tip);
      ctx.fillStyle = DIR; ctx.beginPath(); ctx.moveTo(e[0] + 13 * Math.cos(an), e[1] + 13 * Math.sin(an)); ctx.lineTo(e[0] + 9 * Math.cos(an + 2.2), e[1] + 9 * Math.sin(an + 2.2)); ctx.lineTo(e[0] + 9 * Math.cos(an - 2.2), e[1] + 9 * Math.sin(an - 2.2)); ctx.closePath(); ctx.fill();
      ctx.globalAlpha = seg(arrow, .6, 1); halo('d', e[0] + 26 * Math.cos(an), e[1] + 26 * Math.sin(an) + 6, DIR, 'italic 700 24px "Spectral","LoWSP Math",Georgia,serif');
    }

    /* ---------- side panel: token, variance, score distributions ---------- */
    const { px, py, pw, ph } = V, title = (s, o) => { ctx.globalAlpha = o; plain(s, px, py - 18, INK, mono(600, 13.5)); };
    const s1 = 1 - seg(t, T.fit - .1, T.fit + .4), s2 = seg(t, T.fit + .2, T.fit + .7) * (1 - seg(t, T.probe - .2, T.probe + .3)), s3 = seg(t, T.probe + .3, T.probe + .9);
    if (s1 > 0) {
      title('Prompt tokens', s1);
      const cols = V.narrow ? 17 : 11, c = pw / cols, rows = 5, total = cols * rows, video = total - Math.round(cols * 1.4);
      for (let i = 0; i < total; i++) {
        const x = px + (i % cols) * c, y = py + Math.floor(i / cols) * (c * .84), lastTok = i === total - 1, o = seg(t, .1 + i * .018, .4 + i * .018);
        ctx.globalAlpha = s1 * o; ctx.fillStyle = lastTok ? INK : i < video ? '#d5dbe4' : '#a9b3c1';
        ctx.beginPath(); ctx.roundRect(x, y, c - 4, c * .84 - 4, 2.5); ctx.fill();
      }
      const yb = py + rows * c * .84 + 18; ctx.globalAlpha = s1;
      [['#d5dbe4', 'video'], ['#a9b3c1', 'question'], [INK, 'last token']].reduce((x, [col, s]) => { ctx.fillStyle = col; ctx.fillRect(x, yb - 9, 10, 10); plain(s, x + 15, yb, MUTED, mono(400, 12)); return x + 15 + ctx.measureText(s).width + 14; }, px);
      const o = seg(t, 1.3, 2); ctx.globalAlpha = s1 * o; plain('One dot = hidden state of the last token', px, yb + 26, INK, mono(500, 12));
    }
    if (s2 > 0) {
      title('Variance along each component', s2);
      const m = lam[0], rowH = Math.min(46, ph / 4);
      ['PC1', 'PC2', 'PC3'].forEach((s, i) => {
        const y = py + i * rowH, gone = i === 2, f = outCubic(fits[i]), o = s2 * (gone ? 1 - .5 * fall : 1);
        ctx.globalAlpha = o; plain(s, px, y + 15, gone ? MUTED : INK, mono(600, 12.5));
        ctx.fillStyle = gone ? '#c3cad4' : BLUE; ctx.beginPath(); ctx.roundRect(px + 40, y + 3, Math.max(2, (pw - 104) * lam[i] / m * f), 16, 3); ctx.fill();
        ctx.globalAlpha = o * f; plain(gone ? 'dropped' : 'kept', px + 48 + (pw - 104) * lam[i] / m * f, y + 15, MUTED, mono(400, 12));
      });
      ctx.globalAlpha = s2 * seg(t, T.fit + 3, T.fit + 3.6);
      plain('In the paper, 64 components are kept', px, py + 3 * rowH + 18, MUTED, mono(400, 12)); plain('in each decoder layer.', px, py + 3 * rowH + 35, MUTED, mono(400, 12));
    }
    if (s3 > 0) {
      title(lift > .5 ? 'Position of each state along d' : 'Probe score', s3);
      const LIM = 7, h = ph - 46, base = py + h, sx = v => px + (clamp(v, -LIM, LIM) + LIM) / (2 * LIM) * pw;
      const logit = p => q[0] * p.z[0] / sd[0] + q[1] * p.z[1] / sd[1] + q[2];
      const bw = .62, kde = L => { const vs = pts.filter(p => p.label === L).map(logit), out = []; for (let i = 0; i <= 90; i++) { const x = -LIM + i / 90 * 2 * LIM; let s = 0; for (const v of vs) s += Math.exp(-.5 * ((x - v) / bw) ** 2); out.push([x, s / (vs.length * bw * 2.5066)]); } return out; };
      [[0, TRUE, 'true affirmation'], [1, FALSE, 'false affirmation']].forEach(([L, col]) => {
        const c = kde(L); ctx.beginPath(); ctx.moveTo(sx(-LIM), base); c.forEach(([x, y]) => ctx.lineTo(sx(x), base - y / .34 * h)); ctx.lineTo(sx(LIM), base); ctx.closePath();
        ctx.globalAlpha = s3; ctx.fillStyle = rgba(col, .16); ctx.fill();
        ctx.beginPath(); c.forEach(([x, y], i) => i ? ctx.lineTo(sx(x), base - y / .34 * h) : ctx.moveTo(sx(x), base - y / .34 * h)); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
      });
      ctx.globalAlpha = s3; ctx.strokeStyle = '#9aa4b2'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px, base + .5); ctx.lineTo(px + pw, base + .5); ctx.stroke();
      ctx.setLineDash([5, 4]); ctx.strokeStyle = INK; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(sx(0), py - 4); ctx.lineTo(sx(0), base); ctx.stroke(); ctx.setLineDash([]);
      pts.forEach(p => { ctx.globalAlpha = s3 * .5; ctx.strokeStyle = p.label ? FALSE : TRUE; ctx.lineWidth = 1; const x = sx(logit(p)), y = base + (p.label ? 4 : 13); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 7); ctx.stroke(); });
      ctx.globalAlpha = s3; const ky = base + 40;
      ctx.fillStyle = TRUE; ctx.beginPath(); ctx.arc(px + 5, ky - 4, 4.6, 0, 7); ctx.fill(); plain('true affirmation', px + 15, ky, MUTED, mono(400, 12));
      const kx = px + 15 + ctx.measureText('true affirmation').width + 16;
      ctx.fillStyle = FALSE; ctx.beginPath(); ctx.moveTo(kx + 5, ky - 10); ctx.lineTo(kx + 10.4, ky); ctx.lineTo(kx - .4, ky); ctx.closePath(); ctx.fill(); plain('false affirmation', kx + 16, ky, MUTED, mono(400, 12));
      if (arrow > .5) {
        ctx.globalAlpha = seg(arrow, .5, 1); const y = ky + (V.narrow ? 26 : 34), F = 'italic 500 19px "Spectral","LoWSP Math",Georgia,serif';
        plain('d', px, y, DIR, F); let x = px + 14; plain('=', x, y, INK, '400 17px "Spectral","LoWSP Math",Georgia,serif'); x += 16; plain('P', x, y, INK, F); x += 13; plain('⊤', x, y - 7, INK, '400 11px "Noto Sans","LoWSP Math",sans-serif'); x += 10;
        plain('(', x, y, INK, '400 19px "Spectral","LoWSP Math",Georgia,serif'); x += 7; plain('w', x, y, INK, F); x += 18; ctx.strokeStyle = INK; ctx.lineWidth = 1.1; ctx.beginPath(); ctx.arc(x + 5, y - 5, 5.4, 0, 7); ctx.moveTo(x + 8.4, y - 8.6); ctx.lineTo(x + 1.6, y - 1.4); ctx.stroke(); x += 16; plain('s', x, y, INK, F); x += 10; plain(')', x, y, INK, '400 19px "Spectral","LoWSP Math",Georgia,serif');
      }
    }
    ctx.globalAlpha = 1;
  }

  onWidth(host, w => { size(w); if (tl) tl.redraw(); });
  var tl = player({
    root: host, bar: document.getElementById('spaceBar'), caption: document.getElementById('spaceCaption'),
    chapters, end: T.end, hold: 4, loop: false, draw
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => tl.redraw());

  // Drag the cloud to look around. The view eases back when the pointer is released.
  let grab = null, back = 0;
  canvas.addEventListener('pointerdown', e => { if (e.offsetX > V.px - 20 && !V.narrow || V.narrow && e.offsetY > 360) return; cancelAnimationFrame(back); grab = { x: e.clientX, y: e.clientY, u: { ...user } }; canvas.setPointerCapture(e.pointerId); canvas.classList.add('grabbing'); });
  canvas.addEventListener('pointermove', e => { if (!grab) return; user = { turn: grab.u.turn + (e.clientX - grab.x) / 160, tilt: grab.u.tilt + (e.pointerType === 'touch' ? 0 : (e.clientY - grab.y) / 200) }; tl.redraw(); });
  const release = () => {
    if (!grab) return; grab = null; canvas.classList.remove('grabbing');
    const from = { ...user }, t0 = performance.now();
    const ease = n => { const k = 1 - smooth((n - t0 - 900) / 900); user = { turn: from.turn * k, tilt: from.tilt * k }; tl.redraw(); if (k > 0) back = requestAnimationFrame(ease); };
    back = requestAnimationFrame(ease);
  };
  canvas.addEventListener('pointerup', release); canvas.addEventListener('pointercancel', release);
})();
