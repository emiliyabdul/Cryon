import type { Pixels } from "../types";

export interface FieldOpts {
  color: (v: number) => string;          // colour for a pixel velocity
  gray?: (i: number) => string;           // colour of pixel i left of the seam
  bg: string;
  swipe?: number | null;                  // 0..1 seam position, null = no seam
  reveal?: number | null;                 // 0..~1.05 sweep progress, null = everything
  zoom?: number; dx?: number; pad?: number; dot?: number; lowAlpha?: number;
}
export type Project = (lon: number, lat: number) => [number, number];

/** Draws every pixel as a small square on a canvas, fitted to the data extent. Returns the projection used. */
export function drawField(cv: HTMLCanvasElement, px: Pixels, o: FieldOpts): Project {
  const r = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = Math.round(W * r); cv.height = Math.round(H * r);
  const g = cv.getContext("2d")!;
  g.setTransform(r, 0, 0, r, 0, 0);
  g.fillStyle = o.bg; g.fillRect(0, 0, W, H);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < px.id.length; i++) { x0 = Math.min(x0, px.lon[i]); x1 = Math.max(x1, px.lon[i]); y0 = Math.min(y0, px.lat[i]); y1 = Math.max(y1, px.lat[i]); }
  const pad = o.pad ?? 24, k = Math.cos(((y0 + y1) / 2) * Math.PI / 180);
  const s = Math.min((W - 2 * pad) / ((x1 - x0) * k || 1), (H - 2 * pad) / ((y1 - y0) || 1)) * (o.zoom ?? 1);
  const cx = W / 2 + (o.dx ?? 0), cy = H / 2, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const P: Project = (lon, lat) => [cx + (lon - mx) * k * s, cy - (lat - my) * s];
  const d = Math.max(1.6, 0.0052 * k * s * (o.dot ?? 1));
  const seam = o.swipe != null ? W * o.swipe : -1;
  for (let i = 0; i < px.id.length; i++) {
    const [x, y] = P(px.lon[i], px.lat[i]);
    if (o.reveal != null && (x / W) * 0.75 + (1 - y / H) * 0.25 > o.reveal) continue;
    const rel = !!px.reliable[i], v = px.v[i];
    g.globalAlpha = rel || (seam >= 0 && x < seam) ? 1 : o.lowAlpha ?? 0.45;
    g.fillStyle = seam >= 0 && x < seam && o.gray ? o.gray(i) : o.color(v);
    g.fillRect(x - d / 2, y - d / 2, d, d);
  }
  g.globalAlpha = 1;
  return P;
}
