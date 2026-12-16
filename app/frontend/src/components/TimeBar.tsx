import { useEffect, useRef, useState } from "react";

export type TimeSel = { kind: "past"; pos: number } | { kind: "future"; h: number } | { kind: "none" };

interface Props {
  dates: string[];                 // one per pass
  mean: number[] | null;           // area mean displacement per pass (mm)
  horizons: { label: string; date: string; mean: number | null }[]; // forecast stops after the last pass
  sel: TimeSel;
  onPast: (pos: number) => void;
  onFuture: (h: number) => void;
}

const PAST = 0.8, PAST_NARROW = 0.6; // share of the track for the observed years (narrow: phones); the rest holds the forecast stops

/** One track from the first pass to the last forecast: observed motion on the left, forecast stops on the right. */
export function TimeBar({ dates, mean, horizons, sel, onPast, onFuture }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(700);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    if (box.current) ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  const N = dates.length, H = 58, top = 6, floor = 34, narrow = W < 520, pw = W * (narrow ? PAST_NARROW : PAST), gap = 18, fx0 = pw + gap, fw = W - fx0 - 8;
  const sm = (mean ?? new Array(N).fill(0)).map((_, i, a) => { let s = 0, n = 0; for (let k = -2; k <= 2; k++) { const v = a[i + k]; if (v !== undefined && Number.isFinite(v)) { s += v; n++; } } return n ? s / n : 0; });
  const last = sm[N - 1] ?? 0;
  const fut = horizons.map((h) => (h.mean === null ? last : last + h.mean));
  const lo = Math.min(0, ...sm, ...fut), hi = Math.max(0, ...sm, ...fut);
  const X = (i: number) => (i / Math.max(1, N - 1)) * pw, Y = (v: number) => top + ((hi - v) / (hi - lo || 1)) * (floor - top);
  const FX = (j: number) => fx0 + (horizons.length > 1 ? (j / (horizons.length - 1)) * fw : fw / 2);
  const line = sm.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const area = `M0 ${Y(0)}` + sm.map((v, i) => `L${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join("") + `L${pw} ${Y(0)}Z`;
  const futLine = `M${pw} ${Y(last)}` + fut.map((v, j) => `L${FX(j).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const years: { x: number; y: string }[] = [];
  dates.forEach((d, i) => { if (i > 0 && d.slice(0, 4) !== dates[i - 1].slice(0, 4)) years.push({ x: X(i), y: d.slice(0, 4) }); });
  const past = sel.kind === "past", p = past ? Math.max(0, Math.min(N - 1, sel.pos)) : N - 1;
  const i0 = Math.floor(p), fr = p - i0, kv = sm[i0] + ((sm[Math.min(N - 1, i0 + 1)] ?? sm[i0]) - sm[i0]) * fr;
  const hx = sel.kind === "future" ? FX(sel.h) : X(p), hy = sel.kind === "future" ? Y(fut[sel.h]) : Y(kv);

  const drag = useRef(false);
  const pick = (e: React.PointerEvent) => {
    const r = box.current!.getBoundingClientRect(), x = e.clientX - r.left;
    if (x <= pw + gap / 2) onPast(Math.max(0, Math.min(1, x / pw)) * (N - 1));
    else { let best = 0; horizons.forEach((_, j) => { if (Math.abs(FX(j) - x) < Math.abs(FX(best) - x)) best = j; }); onFuture(best); }
  };
  const key = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const d = e.key === "ArrowRight" ? 1 : -1;
    if (sel.kind === "future") { const j = sel.h + d; if (j < 0) onPast(N - 1); else onFuture(Math.min(horizons.length - 1, j)); }
    else { const i = Math.round(p) + d; if (i > N - 1) onFuture(0); else onPast(Math.max(0, i)); }
  };
  const valueText = sel.kind === "future" ? `forecast ${horizons[sel.h]?.label}` : dates[Math.round(p)];

  return (
    <div ref={box} className={`tbar${sel.kind === "none" ? " idle" : ""}`} role="slider" tabIndex={0} aria-label="Time: observed passes and forecast horizons"
      aria-valuemin={1} aria-valuemax={N + horizons.length} aria-valuenow={sel.kind === "future" ? N + sel.h + 1 : Math.round(p) + 1} aria-valuetext={valueText}
      onKeyDown={key} onPointerDown={(e) => { drag.current = true; e.currentTarget.setPointerCapture(e.pointerId); pick(e); }}
      onPointerMove={(e) => drag.current && pick(e)} onPointerUp={() => (drag.current = false)}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
        <defs>
          <linearGradient id="tb-g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--tow)" stopOpacity=".42" /><stop offset="1" stopColor="var(--tow)" stopOpacity=".02" /></linearGradient>
          <clipPath id="tb-played"><rect x={0} y={0} width={past ? hx : pw} height={H} /></clipPath>
          <pattern id="tb-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2" height="6" style={{ fill: "var(--away)" }} opacity=".09" /></pattern>
        </defs>
        <rect x={fx0 - gap / 2} y={0} width={W - fx0 + gap / 2} height={floor + 4} rx={8} fill="url(#tb-hatch)" />
        <path d={area} style={{ fill: "var(--mid)" }} opacity={0.6} />
        <path d={line} fill="none" strokeWidth={1.6} style={{ stroke: "var(--line-2)" }} />
        <g clipPath="url(#tb-played)">
          <path d={area} fill="url(#tb-g)" />
          <path d={line} fill="none" strokeWidth={1.8} strokeLinejoin="round" style={{ stroke: "var(--tow)" }} />
        </g>
        <path d={futLine} fill="none" strokeWidth={1.8} strokeDasharray="4 4" style={{ stroke: "var(--away)" }} opacity={horizons.some((h) => h.mean !== null) ? 0.9 : 0} />
        <line x1={pw} x2={pw} y1={0} y2={floor + 6} strokeDasharray="2 3" style={{ stroke: "var(--ink-3)" }} />
        {years.filter((t) => !narrow || t.x < pw - 74).map((t) => <text key={t.y} x={t.x} y={H - 4} fontSize={10.5} style={{ fill: "var(--ink-3)" }}>{t.y}</text>)}
        <text x={pw} y={H - 4} fontSize={10.5} textAnchor="end" style={{ fill: "var(--ink-2)", fontWeight: 650 }}>last pass</text>
        {horizons.map((h, j) => {
          const on = sel.kind === "future" && sel.h === j;
          return (
            <g key={h.label}>
              <circle cx={FX(j)} cy={Y(fut[j])} r={on ? 0 : 4} strokeWidth={2} style={{ fill: "var(--panel)", stroke: "var(--away)" }} />
              {(!narrow || on || (sel.kind !== "future" && (j === 0 || j === horizons.length - 1))) &&
                <text x={FX(j)} y={H - 4} fontSize={10.5} textAnchor={narrow && j === horizons.length - 1 && !on ? "end" : "middle"} style={{ fill: on ? "var(--away)" : "var(--ink-3)", fontWeight: on ? 750 : 500 }}>{h.label}</text>}
            </g>
          );
        })}
        {sel.kind !== "none" && (
          <g className={`tbar-head${sel.kind === "future" ? " snap" : ""}`} transform={`translate(${hx.toFixed(1)} 0)`}>
            <line y1={0} y2={floor + 6} strokeWidth={2} style={{ stroke: "var(--ink)" }} />
            <circle cy={hy} r={6.5} strokeWidth={3} style={{ fill: "var(--panel)", stroke: sel.kind === "future" ? "var(--away)" : "var(--tow)" }} />
          </g>
        )}
      </svg>
    </div>
  );
}
