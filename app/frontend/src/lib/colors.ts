export type Theme = "light" | "dark";
type Stop = [number, [number, number, number]];

// Diverging line-of-sight scale: crimson = away from the satellite (sinking), indigo = toward it.
export const SCALES: Record<Theme, Stop[]> = {
  light: [[-30, [110, 10, 28]], [-10, [200, 36, 60]], [-3, [238, 150, 162]], [0, [222, 220, 232]], [3, [160, 174, 236]], [10, [67, 87, 201]], [30, [26, 36, 110]]],
  dark: [[-30, [255, 178, 190]], [-10, [255, 77, 106]], [-3, [196, 58, 88]], [0, [48, 52, 92]], [3, [76, 96, 214]], [10, [127, 146, 255]], [30, [195, 203, 255]]],
};
const css = (t: Theme) => SCALES[t].map(([v, c]) => `rgb(${c.join(",")}) ${((v + 30) / 60 * 100).toFixed(0)}%`).join(",");
export const GRAD: Record<Theme, string> = { light: `linear-gradient(90deg,${css("light")})`, dark: `linear-gradient(90deg,${css("dark")})` };
export const QOP = { high: 0.95, medium: 0.6, low: 0.28 } as const;
export const QN = { high: 3, medium: 2, low: 1 } as const;
export const CUM_DIV = 4;  // cumulative mm are divided by this before colouring, so +-120 mm spans the scale

export function vColor(v: number, theme: Theme): string {
  const S = SCALES[theme];
  v = Math.max(-30, Math.min(30, v));
  for (let i = 0; i < S.length - 1; i++) {
    const [a, ca] = S[i], [b, cb] = S[i + 1];
    if (v <= b) {
      const t = (v - a) / (b - a);
      return "rgb(" + ca.map((c, j) => Math.round(c + (cb[j] - c) * t)).join(",") + ")";
    }
  }
  return "rgb(" + S[S.length - 1][1].join(",") + ")";
}

/** MapLibre interpolate expression equal to vColor, over a property that already holds the scaled value. */
export function colorExpr(theme: Theme, prop = "val"): unknown[] {
  const e: unknown[] = ["interpolate", ["linear"], ["get", prop]];
  for (const [v, c] of SCALES[theme]) e.push(v, `rgb(${c.join(",")})`);
  return e;
}

export const fmtV = (v: number) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(1);
export const fmtMM = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(1) + " mm";
export const iso = (t: number) => new Date(t).toISOString().slice(0, 10);
export const DAY = 86_400_000;
export const toT = (d: string) => Date.parse(d + "T00:00:00Z");
