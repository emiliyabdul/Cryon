export type Theme = "light" | "dark";
type Stop = [number, [number, number, number]];

export const SCALES: Record<Theme, Stop[]> = {
  light: [[-30, [178, 24, 43]], [-20, [214, 96, 77]], [-10, [244, 165, 130]], [0, [212, 212, 216]], [10, [146, 197, 222]], [20, [67, 147, 195]], [30, [33, 102, 172]]],
  dark: [[-30, [255, 82, 82]], [-20, [236, 112, 96]], [-10, [176, 112, 104]], [0, [82, 82, 91]], [10, [96, 132, 172]], [20, [82, 152, 232]], [30, [100, 176, 255]]],
};
export const GRAD: Record<Theme, string> = {
  light: "linear-gradient(90deg,#b2182b,#d6604d 17%,#f4a582 33%,#d4d4d8 50%,#92c5de 67%,#4393c3 83%,#2166ac)",
  dark: "linear-gradient(90deg,#ff5252,#ec7060 17%,#b07068 33%,#52525b 50%,#6084ac 67%,#5298e8 83%,#64b0ff)",
};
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
