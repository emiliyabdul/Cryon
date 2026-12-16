import { useMemo, useState } from "react";
import { chart, toFc, type ChartIn, type ChartOut } from "./lib/chart";
import { fmtMM, iso, toT } from "./lib/colors";
import type { Forecast } from "./types";

interface Props {
  W: number; H: number; input: ChartIn;
  /** Extra tooltip rows for a hovered step. */
  tooltip?: (c: ChartOut, i: number) => { k: string; v: string; c: string }[];
  showOrigin?: boolean;
  nowLabel?: boolean;
}

/** SVG chart in the design's style. Paths come from lib/chart.ts. */
export function Chart({ W, H, input, tooltip, showOrigin = true }: Props) {
  const c = useMemo(() => chart(input), [input]);
  const [hov, setHov] = useState<number | null>(null);
  const hp = hov !== null ? c.hpts[hov] : null;
  const move = (e: React.MouseEvent<HTMLDivElement>) => {
    const rc = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rc.left) * W) / rc.width;
    let best = -1, bd = 1e9;
    c.hpts.forEach((p, i) => { const d = Math.abs(p.x - x); if (d < bd) { bd = d; best = i; } });
    setHov(bd > 20 || !tooltip ? null : best);
  };
  const rows = hp && tooltip ? tooltip(c, hov!) : [];
  // Replays the draw-in only when the series itself changes, not when the "now" marker moves during playback.
  const drawKey = `${input.t.length}|${input.t[0]}|${input.y.length}|${input.y[input.y.length - 1]}|${input.fc?.origin ?? ""}`;
  return (
    <div onMouseMove={move} onMouseLeave={() => setHov(null)} style={{ position: "relative", height: H }}>
      <svg key={drawKey} className="chart-draw" width={W} height={H} style={{ position: "absolute", inset: 0, overflow: "visible" }}>
        <path d={c.win} style={{ fill: "var(--tow-tint)" }} />
        <path d={c.grid} fill="none" style={{ stroke: "var(--border)" }} />
        <path d={c.zero} fill="none" style={{ stroke: "var(--border-2)" }} />
        <path d={c.origin} fill="none" strokeDasharray="2 3" style={{ stroke: "var(--text-3)" }} />
        <path d={c.now} fill="none" strokeDasharray="2 3" style={{ stroke: "var(--text-3)" }} />
        <path className="late" d={c.iqr} style={{ fill: "var(--sel-soft)" }} />
        <path className="late" d={c.band} style={{ fill: "var(--fc-band)" }} />
        <path className="obs-line" pathLength={1} d={c.obs} fill="none" strokeWidth={1.5} strokeLinejoin="round" style={{ stroke: "var(--obs)" }} />
        <path className="late" d={c.filled} strokeWidth={1.2} style={{ fill: "var(--panel)", stroke: "var(--base)" }} />
        <path className="late" d={c.base} fill="none" strokeWidth={1.5} strokeDasharray="1.5 3" strokeLinecap="round" style={{ stroke: "var(--base)" }} />
        <path className="late" d={c.model} fill="none" strokeWidth={2} strokeDasharray={c.dash} style={{ stroke: "var(--fc)" }} />
        <path className="late" d={c.dots} strokeWidth={1} style={{ fill: "var(--fc)", stroke: "var(--panel)" }} />
        <path className="late" d={c.diam} strokeWidth={1} style={{ fill: "var(--obs)", stroke: "var(--panel)" }} />
        {hp && <path d={`M${hp.x.toFixed(1)} ${c.mt}V${H - c.mb}`} fill="none" style={{ stroke: "var(--text-3)" }} />}
      </svg>
      {c.yt.map((t, i) => (
        <span key={i} style={{ position: "absolute", left: 0, width: 26, textAlign: "right", top: t.y, transform: "translateY(-50%)", fontSize: 10, color: "var(--text-3)" }}>{t.l}</span>
      ))}
      {c.xt.map((t, i) => (
        <span key={i} style={{ position: "absolute", top: H - 14, left: t.x, transform: "translateX(-50%)", fontSize: 10, color: "var(--text-3)" }}>{t.l}</span>
      ))}
      {showOrigin && c.hasOrigin && (
        <span style={{ position: "absolute", top: -4, left: c.ox, transform: "translateX(-100%)", paddingRight: 5, fontSize: 10, color: "var(--text-2)", whiteSpace: "nowrap" }}>origin {c.originDate}</span>
      )}
      {hp && rows.length > 0 && (
        <div className="anim-fade" style={{ position: "absolute", top: 12, left: hp.x > W - 190 ? hp.x - 184 : hp.x + 10, width: 176, pointerEvents: "none", display: "flex", flexDirection: "column", gap: 3, padding: "8px 10px", borderRadius: 10, background: "var(--panel)", boxShadow: "var(--lift)", fontSize: 11, zIndex: 2 }}>
          <span style={{ fontWeight: 600, fontSize: 12 }}>{iso(hp.t)}</span>
          {rows.map((r, i) => (
            <span key={i} style={{ display: "flex", justifyContent: "space-between", gap: 8, color: "var(--text-2)" }}>
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}><span style={{ width: 7, height: 7, borderRadius: 2, background: r.c }} />{r.k}</span>
              <span style={{ color: "var(--text)" }}>{r.v}</span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export { toFc, fmtMM, toT };
export type { Forecast };
