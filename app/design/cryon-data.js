// Synthetic demo data for Cryon mockups. Mirrors the shapes of /api/pixels, /api/pixel, /api/ranking.
(function () {
  const DAY = 86400000;
  const AREAS = {
    A: { key: 'A', name: 'Ganja – Mingachevir', full: 'Ganja / Mingachevir / western Kura lowland', bbox: [45.0, 40.3, 47.5, 41.2], start: '2015-01-13', end: '2020-08-14', step: 0.032, seed: 17,
      bowls: [[47.05, 40.74, -24, 0.07, 'Mingachevir SE'], [46.36, 40.68, -15, 0.06, 'Ganja south'], [47.2, 40.55, -10, 0.1, 'Yevlakh'], [45.62, 40.98, 7, 0.12, 'Tovuz uplift'], [46.0, 40.45, -6, 0.18, 'Dashkasan foothills'], [46.7, 40.95, 4, 0.1, 'Kura north bank']],
      hole: [46.86, 40.8, 47.04, 40.98], hilly: (x, y) => y > 41.0,
      places: [['Ganja', 40.6828, 46.3606, 'city'], ['Mingachevir', 40.7703, 47.0496, 'city'], ['Yevlakh', 40.6183, 47.15, 'city'], ['Shamkir', 40.8297, 46.0178, 'town'], ['Tovuz', 40.9925, 45.6283, 'town'], ['Goranboy', 40.61, 46.79, 'town'], ['Mingachevir Reservoir', 40.9, 46.95, 'water']],
      poly: [[46.22, 40.75], [46.41, 40.79], [46.5, 40.71], [46.47, 40.6], [46.31, 40.57], [46.2, 40.64]], polyName: 'Ganja' },
    B: { key: 'B', name: 'Nakhchivan', full: 'Nakhchivan', bbox: [44.8, 38.8, 46.2, 39.9], start: '2015-01-25', end: '2020-10-25', step: 0.026, seed: 29,
      bowls: [[45.41, 39.21, -14, 0.06, 'Nakhchivan city'], [44.98, 39.5, -18, 0.07, 'Sharur plain'], [45.65, 39.02, -8, 0.1, 'Julfa'], [45.9, 39.55, 6, 0.12, 'NE uplands']],
      hole: null, hilly: (x, y) => y > 39.55 || (x > 45.6 && y > 39.3),
      places: [['Nakhchivan', 39.2089, 45.4122, 'city'], ['Sharur', 39.5536, 44.9846, 'town'], ['Julfa', 38.9558, 45.6308, 'town'], ['Ordubad', 38.9081, 46.0278, 'town'], ['Shahbuz', 39.4083, 45.5739, 'town']],
      poly: [[45.3, 39.28], [45.48, 39.3], [45.53, 39.2], [45.45, 39.12], [45.32, 39.14]], polyName: 'Nakhchivan' },
  };
  const BAND = { A: [5.41, 5.65, 5.49, 6.10, 6.92], B: [7.88, 8.29, 8.58, 11.30, 13.37] };
  const HZ = [1, 2, 3, 8, 15];
  const QN = { high: 3, medium: 2, low: 1 };
  const SCALES = {
    light: [[-30, [178, 24, 43]], [-20, [214, 96, 77]], [-10, [244, 165, 130]], [0, [212, 212, 216]], [10, [146, 197, 222]], [20, [67, 147, 195]], [30, [33, 102, 172]]],
    dark: [[-30, [255, 82, 82]], [-20, [236, 112, 96]], [-10, [176, 112, 104]], [0, [82, 82, 91]], [10, [96, 132, 172]], [20, [82, 152, 232]], [30, [100, 176, 255]]],
  };
  function vColor(v, theme) {
    const S = SCALES[theme] || SCALES.light;
    v = Math.max(-30, Math.min(30, v));
    for (let i = 0; i < S.length - 1; i++) {
      const [a, ca] = S[i], [b, cb] = S[i + 1];
      if (v <= b) { const t = (v - a) / (b - a); return 'rgb(' + ca.map((c, j) => Math.round(c + (cb[j] - c) * t)).join(',') + ')'; }
    }
    const l = S[S.length - 1][1]; return 'rgb(' + l.join(',') + ')';
  }
  function mulberry(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gauss(r) { const u = r() || 1e-9, v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const C = {};
  function km(a, b) { const c = Math.cos(a[1] * Math.PI / 180); return Math.hypot((a[0] - b[0]) * 111.32 * c, (a[1] - b[1]) * 110.57); }

  function pixels(k) {
    if (C['px' + k]) return C['px' + k];
    const a = AREAS[k], r = mulberry(a.seed), [w, s, e, n] = a.bbox, pts = [];
    let i = 0;
    for (let lat = s + a.step / 2; lat < n; lat += a.step) for (let lon = w + a.step / 2; lon < e; lon += a.step) {
      const x = lon + (r() - 0.5) * a.step * 0.8, y = lat + (r() - 0.5) * a.step * 0.8;
      const drop = r(), hilly = a.hilly(x, y);
      if (a.hole && x > a.hole[0] && x < a.hole[2] && y > a.hole[1] && y < a.hole[3]) continue;
      if (drop < (hilly ? 0.6 : 0.28)) continue;
      let v = 0;
      for (const [bx, by, amp, sg] of a.bowls) { const d2 = ((x - bx) * Math.cos(y * Math.PI / 180)) ** 2 + (y - by) ** 2; v += amp * Math.exp(-d2 / (2 * sg * sg)); }
      v += gauss(r) * 1.4;
      const q = r() * (hilly ? 0.7 : 1);
      const quality = q > 0.5 ? 'high' : q > 0.22 ? 'medium' : 'low';
      const reliable = quality === 'high' ? r() < 0.9 : quality === 'medium' ? r() < 0.45 : false;
      const bx = Math.floor((x - w) / 0.25), by = Math.floor((y - s) / 0.25);
      const m = Math.floor((Math.abs(Math.sin(bx * 12.9898 + by * 78.233 + a.seed) * 43758.5453) % 1) * 20);
      pts.push({ id: 1000 + 2 * (i++), lon: x, lat: y, v: Math.round(v * 100) / 100, quality, reliable, split: m < 4 ? 'test' : m < 7 ? 'val' : 'train', q });
    }
    const rel = pts.filter(p => p.reliable).sort((p, q) => Math.abs(q.v) - Math.abs(p.v));
    const top = rel[0];
    if (k === 'A') Object.assign(top, { id: 4975, v: -24.62, quality: 'high', split: 'test', q: 0.99 });
    else Object.assign(top, { id: 1187, v: Math.min(top.v, -18.4), quality: 'high', split: 'test', q: 0.99 });
    const ins = pts.find(p => p.quality === 'low' && Math.abs(p.v) > 6 && Math.abs(p.v) < 14 && !a.hilly(p.lon, p.lat));
    if (ins) Object.assign(ins, { id: k === 'A' ? 2311 : 1393, insufficient: true, split: 'train', reliable: false });
    pts.sort((p, q) => QN[p.quality] - QN[q.quality] || p.q - q.q);
    pts.byId = new Map(pts.map(p => [p.id, p]));
    C['px' + k] = pts;
    return pts;
  }

  function epochs(k) {
    const a = AREAS[k], T0 = Date.parse(a.start + 'T00:00:00Z'), T1 = Date.parse(a.end + 'T00:00:00Z');
    const n = Math.round((T1 - T0) / (12 * DAY)) + 1;
    return { T0, T1, n, t: Array.from({ length: n }, (_, i) => T0 + i * 12 * DAY) };
  }

  function detail(k, id) {
    const key = 'd' + k + id;
    if (C[key]) return C[key];
    const px = pixels(k).byId.get(id);
    if (!px) return null;
    const { n, t } = epochs(k);
    const r = mulberry(id * 7 + (k === 'A' ? 1 : 2));
    const sig = { high: 0.9, medium: 1.7, low: 2.8 }[px.quality], amp = 1.5 + r() * 2.5, ph = r() * 6.28;
    const fp = px.insufficient ? 0.3 : { high: 0.04, medium: 0.08, low: 0.15 }[px.quality];
    const disp = [], filled = [];
    let rw = 0;
    for (let i = 0; i < n; i++) {
      const ty = i * 12 / 365.25;
      rw += gauss(r) * 0.3;
      let d = px.v * ty + amp * Math.sin(2 * Math.PI * ty + ph) + rw + gauss(r) * sig;
      const fl = i > 0 && r() < (px.insufficient && i > n - 50 ? 0.75 : fp);
      if (fl) d = disp[i - 1];
      disp.push(d); filled.push(fl);
    }
    const d0 = disp[0];
    for (let i = 0; i < n; i++) disp[i] = Math.round((disp[i] - d0) * 100) / 100;
    const block = (oi, backtest) => {
      const xs = [], ys = [];
      for (let i = Math.max(0, oi - 29); i <= oi; i++) if (!filled[i]) { xs.push(i); ys.push(disp[i]); }
      const mx = xs.reduce((s, x) => s + x, 0) / xs.length, my = ys.reduce((s, y) => s + y, 0) / ys.length;
      let num = 0, den = 0;
      xs.forEach((x, j) => { num += (x - mx) * (ys[j] - my); den += (x - mx) ** 2; });
      const slope = (den ? num / den : 0) * 0.5 + px.v * 12 / 365.25 * 0.5;
      const last = disp[oi], b = BAND[k];
      const out = { originT: t[oi], origin: iso(t[oi]), last, t: [], model: [], lo: [], hi: [], base: [], obs: backtest ? [] : null };
      HZ.forEach((h, j) => {
        const m = last + slope * h + gauss(r) * 0.5 * Math.sqrt(h);
        out.t.push(t[oi] + h * 12 * DAY); out.model.push(m); out.lo.push(m - b[j]); out.hi.push(m + b[j]);
        out.base.push(last + slope * h * 0.55);
        if (backtest) out.obs.push(disp[oi + h]);
      });
      return out;
    };
    const det = { px, t, disp, filled, filledPct: Math.round(filled.filter(Boolean).length / n * 100), insufficient: !!px.insufficient,
      backtest: px.insufficient ? null : block(n - 16, true), forecast: px.insufficient ? null : block(n - 1, false) };
    C[key] = det;
    return det;
  }

  function stats(list) {
    const vs = list.map(p => p.v).sort((a, b) => a - b);
    const q = f => vs.length ? vs[Math.min(vs.length - 1, Math.floor(f * vs.length))] : 0;
    return { n: list.length, rel: list.filter(p => p.reliable).length, mean: vs.reduce((s, v) => s + v, 0) / (vs.length || 1), p05: q(0.05), p25: q(0.25), p50: q(0.5), p75: q(0.75), p95: q(0.95), min: vs[0] || 0, max: vs[vs.length - 1] || 0 };
  }

  function meanSeries(k, st, seed) {
    const { n, t } = epochs(k), r = mulberry(seed);
    const y = [], lo = [], hi = [];
    for (let i = 0; i < n; i++) {
      const ty = i * 12 / 365.25, s = 1.2 * Math.sin(2 * Math.PI * ty + 0.8);
      y.push(st.mean * ty + s + gauss(r) * 0.35); lo.push(st.p25 * ty + s); hi.push(st.p75 * ty + s);
    }
    const oi = n - 1, last = y[oi], slope = st.mean * 12 / 365.25, b = BAND[k];
    const fc = { originT: t[oi], origin: iso(t[oi]), last, t: [], model: [], lo: [], hi: [], base: [] };
    HZ.forEach((h, j) => { const m = last + slope * h; fc.t.push(t[oi] + h * 12 * DAY); fc.model.push(m); fc.lo.push(m - b[j] * 0.6); fc.hi.push(m + b[j] * 0.6); fc.base.push(last + slope * h * 0.55); });
    return { t, y, lo, hi, fc };
  }

  function hotspots(k) {
    if (C['hs' + k]) return C['hs' + k];
    const a = AREAS[k], pts = pixels(k);
    const out = a.bowls.map((b, i) => {
      const c = [b[0], b[1]], rad = b[3] * 111 * 1.35;
      const mem = pts.filter(p => p.reliable && Math.abs(p.v) >= 5 && Math.sign(p.v) === Math.sign(b[2]) && km([p.lon, p.lat], c) < rad);
      const st = stats(mem);
      return { key: k + i, name: b[4], lon: b[0], lat: b[1], radKm: rad, km2: Math.PI * rad * rad * Math.min(1, mem.length / 260 + 0.25), members: mem.sort((p, q) => Math.abs(q.v) - Math.abs(p.v)), st, kind: b[2] < 0 ? 'Subsiding' : 'Uplift' };
    }).filter(h => h.st.n >= 6).sort((p, q) => Math.abs(q.st.mean) - Math.abs(p.st.mean));
    out.forEach((h, i) => { h.id = 'H-' + String(i + 1).padStart(2, '0'); h.series = meanSeries(k, h.st, 100 + i); });
    C['hs' + k] = out;
    return out;
  }

  function inPoly(x, y, poly) {
    let c = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) c = !c;
    }
    return c;
  }
  function polyKm2(poly) {
    const lat0 = poly.reduce((s, p) => s + p[1], 0) / poly.length, kx = 111.32 * Math.cos(lat0 * Math.PI / 180), ky = 110.57;
    let s = 0;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) s += (poly[j][0] * kx) * (poly[i][1] * ky) - (poly[i][0] * kx) * (poly[j][1] * ky);
    return Math.abs(s / 2);
  }
  function iso(t) { return new Date(t).toISOString().slice(0, 10); }

  window.CryonData = { AREAS, BAND, HZ, QN, DAY, vColor, pixels, epochs, detail, hotspots, stats, meanSeries, inPoly, polyKm2, iso, km };
})();
