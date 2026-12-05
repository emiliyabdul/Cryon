import type { Pixels } from "../types";

export const PAD = { left: 24, right: 64, top: 68, bottom: 88 };

/** Median nearest-neighbour distance (degrees) over a sample: the pixel grid spacing. */
export function gridSpacingDeg(p: Pixels): number {
  const n = Math.min(p.id.length, 250), stride = Math.max(1, Math.floor(p.id.length / n)), ds: number[] = [];
  for (let a = 0; a < p.id.length; a += stride) {
    let best = Infinity;
    for (let b = 0; b < p.id.length; b += Math.max(1, Math.floor(p.id.length / 4000))) {
      if (a === b) continue;
      const d = Math.hypot(p.lon[a] - p.lon[b], p.lat[a] - p.lat[b]);
      if (d > 0 && d < best) best = d;
    }
    if (best < Infinity) ds.push(best);
  }
  ds.sort((x, y) => x - y);
  return ds.length ? ds[Math.floor(ds.length / 2)] : 0.003;
}

export function histogram(vs: number[]) {
  const bins: { lo: number; n: number }[] = [];
  for (let v = -30; v < 14; v += 2) bins.push({ lo: v, n: 0 });
  for (const v of vs) bins[Math.floor((Math.max(-30, Math.min(13.9, v)) + 30) / 2)].n++;
  return { bins, max: Math.max(1, ...bins.map((b) => b.n)) };
}

export function spark(y: (number | null)[], w: number, h: number): string {
  const v = y.map((x, i) => [i, x] as const).filter((p): p is readonly [number, number] => p[1] !== null && !Number.isNaN(p[1]));
  if (v.length < 2) return "";
  const pts = v.filter((_, i) => i % 3 === 0);
  const lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1])), n = y.length - 1 || 1;
  return pts.map((p, j) => (j ? "L" : "M") + ((p[0] / n) * w).toFixed(1) + " " + (2 + ((hi - p[1]) / (hi - lo || 1)) * (h - 4)).toFixed(1)).join("");
}

export function circlePolygon(lon: number, lat: number, rKm: number, n = 64): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const a = (i / n) * 2 * Math.PI;
    out.push([lon + (rKm * Math.cos(a)) / (111.32 * Math.cos((lat * Math.PI) / 180)), lat + (rKm * Math.sin(a)) / 110.57]);
  }
  return out;
}

/** True when the user asked the OS for less motion. */
export const reducedMotion = (): boolean => typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;
