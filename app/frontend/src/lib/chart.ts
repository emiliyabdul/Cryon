/** Port of chart() from the Claude Design canvas: builds SVG path strings for a time-series card. */
import { DAY, toT, iso } from "./colors";
import type { Forecast } from "../types";

export interface FcIn { originT: number; origin: string; last: number; t: number[]; model: number[]; lo: number[]; hi: number[]; base: number[]; obs: (number | null)[] | null }
export interface ChartIn {
  W: number; H: number; t0: number; t: number[]; y: (number | null)[]; filled?: boolean[];
  iqr?: { lo: (number | null)[]; hi: (number | null)[] }; fc?: FcIn | null; obsLater?: boolean; nowT?: number | null; dash?: string;
  /** Optional shaded time window [t0, t1], e.g. the model's input window. */
  win?: [number, number] | null;
}
export interface HoverPt { t: number; x: number; hi?: number; fj?: number }
export interface ChartOut {
  W: number; H: number; grid: string; zero: string; obs: string; filled: string; iqr: string; band: string; model: string; dots: string;
  base: string; diam: string; origin: string; now: string; win: string; hasOrigin: boolean; ox: number; originDate: string; dash: string;
  yt: { y: number; l: string }[]; xt: { x: number; l: string }[]; hpts: HoverPt[]; mt: number; mb: number;
}

export function toFc(f: Forecast | null): FcIn | null {
  if (!f) return null;
  const n = (a: (number | null)[]) => a.map((v) => (v === null ? NaN : v));
  return {
    originT: toT(f.origin_date), origin: f.origin_date, last: f.last_value_mm, t: f.dates.map(toT), model: n(f.model_mm), lo: n(f.lo_mm),
    hi: n(f.hi_mm), base: n(f.baseline_mm), obs: f.observed_mm ? f.observed_mm.map((v) => (v === null ? null : v)) : null,
  };
}

function niceStep(raw: number): number {
  const p = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

const ok = (v: number | null | undefined): v is number => v !== null && v !== undefined && !Number.isNaN(v);

export function chart(o: ChartIn): ChartOut {
  const { W, H } = o, ml = 32, mr = 8, mt = 10, mb = 22, iw = W - ml - mr, ih = H - mt - mb;
  const f = o.fc ?? null;
  const t1 = Math.max(o.t[o.t.length - 1], f ? f.t[f.t.length - 1] : 0) + 20 * DAY, t0 = o.t0;
  const idx: number[] = [];
  o.t.forEach((t, i) => { if (t >= t0) idx.push(i); });
  let ys: number[] = idx.map((i) => o.y[i]).filter(ok);
  if (o.iqr) ys = ys.concat(idx.map((i) => o.iqr!.lo[i]).filter(ok), idx.map((i) => o.iqr!.hi[i]).filter(ok));
  if (f) {
    ys = ys.concat(f.lo, f.hi, f.base, f.model, [f.last]).filter(ok);
    if (f.obs && o.obsLater) ys = ys.concat(f.obs.filter(ok));
  }
  if (!ys.length) ys = [0, 1];
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const pad = (hi - lo) * 0.06 || 2;
  lo -= pad; hi += pad;
  const st = niceStep((hi - lo) / 4), y0 = Math.floor(lo / st) * st, y1 = Math.ceil(hi / st) * st;
  const sx = (t: number) => ml + ((t - t0) / (t1 - t0)) * iw, sy = (v: number) => mt + ((y1 - v) / (y1 - y0)) * ih;
  const P = (pts: [number, number][]) => pts.map((p, j) => (j ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("");
  /** Line that breaks wherever a value is missing. */
  const line = (xs: number[], vs: (number | null)[]) => {
    let d = "", pen = false;
    xs.forEach((x, j) => {
      const v = vs[j];
      if (!ok(v)) { pen = false; return; }
      d += (pen ? "L" : "M") + x.toFixed(1) + " " + sy(v).toFixed(1);
      pen = true;
    });
    return d;
  };
  const circ = (x: number, y: number, r: number) => `M${(x - r).toFixed(1)} ${y.toFixed(1)}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
  const yt: { y: number; l: string }[] = [], xt: { x: number; l: string }[] = [];
  let grid = "";
  for (let v = y0; v <= y1 + 1e-9; v += st) {
    const y = sy(v);
    grid += `M${ml} ${y.toFixed(1)}H${W - mr}`;
    yt.push({ y, l: (v < 0 ? "−" : "") + Math.abs(+v.toFixed(1)) });
  }
  const yr0 = new Date(t0).getUTCFullYear(), yr1 = new Date(t1).getUTCFullYear();
  for (let yr = yr0; yr <= yr1; yr++) {
    const t = Date.UTC(yr, 0, 1);
    if (t > t0 && t < t1) xt.push({ x: sx(t), l: String(yr) });
  }
  const c: ChartOut = {
    W, H, grid, yt, xt, zero: y0 < 0 && y1 > 0 ? `M${ml} ${sy(0).toFixed(1)}H${W - mr}` : "",
    obs: line(idx.map((i) => sx(o.t[i])), idx.map((i) => o.y[i])),
    filled: o.filled ? idx.filter((i) => o.filled![i] && ok(o.y[i])).map((i) => circ(sx(o.t[i]), sy(o.y[i]!), 2.6)).join("") : "",
    iqr: "", band: "", model: "", dots: "", base: "", diam: "", origin: "", now: "", win: "", hasOrigin: false, ox: 0, originDate: "", dash: o.dash || "", mt, mb, hpts: [],
  };
  if (o.iqr) {
    const top = idx.filter((i) => ok(o.iqr!.hi[i]) && ok(o.iqr!.lo[i]));
    c.iqr = P(top.map((i) => [sx(o.t[i]), sy(o.iqr!.hi[i]!)] as [number, number]).concat(top.map((i) => [sx(o.t[i]), sy(o.iqr!.lo[i]!)] as [number, number]).reverse())) + "Z";
  }
  if (o.win) { const a = sx(Math.max(t0, o.win[0])), b = sx(o.win[1]); c.win = `M${a.toFixed(1)} ${mt}H${b.toFixed(1)}V${H - mb}H${a.toFixed(1)}Z`; }
  if (o.nowT) c.now = `M${sx(o.nowT).toFixed(1)} ${mt}V${H - mb}`;
  const hp = new Map<number, HoverPt>();
  idx.forEach((i) => hp.set(o.t[i], { t: o.t[i], x: sx(o.t[i]), hi: i }));
  if (f) {
    const ft = [f.originT, ...f.t];
    const at = (arr: number[], j: number) => (j ? arr[j - 1] : f.last);
    c.band = P(ft.map((t, j) => [sx(t), sy(at(f.hi, j))] as [number, number]).concat(ft.map((t, j) => [sx(t), sy(at(f.lo, j))] as [number, number]).reverse())) + "Z";
    c.model = P(ft.map((t, j) => [sx(t), sy(at(f.model, j))] as [number, number]));
    c.dots = f.t.map((t, j) => circ(sx(t), sy(f.model[j]), 2.8)).join("");
    c.base = P(ft.map((t, j) => [sx(t), sy(at(f.base, j))] as [number, number]));
    if (o.obsLater && f.obs)
      c.diam = f.t.map((t, j) => {
        const v = f.obs![j];
        if (!ok(v)) return "";
        const x = sx(t), y = sy(v);
        return `M${x.toFixed(1)} ${(y - 4.5).toFixed(1)}L${(x + 4.5).toFixed(1)} ${y.toFixed(1)}L${x.toFixed(1)} ${(y + 4.5).toFixed(1)}L${(x - 4.5).toFixed(1)} ${y.toFixed(1)}Z`;
      }).join("");
    const ox = sx(f.originT);
    c.origin = `M${ox.toFixed(1)} ${mt}V${H - mb}`; c.hasOrigin = true; c.ox = ox; c.originDate = f.origin;
    f.t.forEach((t, j) => { const e = hp.get(t) ?? { t, x: sx(t) }; e.fj = j; hp.set(t, e); });
  }
  c.hpts = [...hp.values()].sort((a, b) => a.t - b.t);
  return c;
}

export { iso };
