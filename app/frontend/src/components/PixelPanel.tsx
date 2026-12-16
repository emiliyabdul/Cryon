import { useEffect, useMemo, useRef, useState } from "react";
import { Chart } from "../Chart";
import { Icon, Q3 } from "../Cards";
import { toFc, type ChartIn } from "../lib/chart";
import { fmtV, toT } from "../lib/colors";
import type { Forecast, PixelDetail, Place } from "../types";

interface Props {
  d: PixelDetail; places: Place[]; hotspotOf: string | null; modelLabel: string; baselineName: string; band: number[];
  isB: boolean; bNote: string; disclaimer: string; attribution: string; onClose: () => void;
}

const WIND = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
/** "3.2 km SE of Ganja": the nearest named place, so a pixel id means something on the ground. */
function nearest(lon: number, lat: number, places: Place[]): string {
  let best: Place | null = null, bd = Infinity;
  for (const p of places) {
    const dx = (lon - p.lon) * 111.32 * Math.cos((lat * Math.PI) / 180), dy = (lat - p.lat) * 110.57, d = Math.hypot(dx, dy);
    if (d < bd) { bd = d; best = p; }
  }
  if (!best) return "";
  const dx = (lon - best.lon) * Math.cos((lat * Math.PI) / 180), dy = lat - best.lat;
  const dir = WIND[(Math.round(((Math.atan2(dx, dy) * 180) / Math.PI + 360) / 45) % 8)];
  return bd < 1 ? `in ${best.name}` : `${bd.toFixed(1)} km ${dir} of ${best.name}`;
}
const days = (h: number) => `${h * 12} days`;
const mm = (v: number | null | undefined, sign = true) => (v === null || v === undefined || Number.isNaN(v) ? "–" : sign ? `${fmtV(v)}` : v.toFixed(1));

function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null), [w, setW] = useState(330);
  useEffect(() => { const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width))); if (ref.current) ro.observe(ref.current); return () => ro.disconnect(); }, []);
  return [ref, w];
}

function csvFor(d: PixelDetail, disclaimer: string, attribution: string): string {
  const L = [`# Cryon pixel ${d.area}/${d.pixel_id} at ${d.lat.toFixed(5)} N, ${d.lon.toFixed(5)} E. Line-of-sight displacement in mm relative to the first date.`, `# ${disclaimer}`, `# ${attribution}`,
    "section,date,value_mm,filled_or_horizon_steps,model_mm,lo_mm,hi_mm,baseline_mm,observed_mm"];
  d.history.dates.forEach((t, i) => L.push(`history,${t},${d.history.disp_mm[i] ?? ""},${d.history.filled[i] ? 1 : 0},,,,,`));
  const block = (k: string, f: Forecast | null) => f?.dates.forEach((t, j) => L.push(`${k},${t},,${f.horizons[j]},${f.model_mm[j] ?? ""},${f.lo_mm[j] ?? ""},${f.hi_mm[j] ?? ""},${f.baseline_mm[j] ?? ""},${f.observed_mm?.[j] ?? ""}`));
  block("forecast", d.forecast); block("backtest", d.backtest);
  return L.join("\n");
}

/** Everything known about one pixel: where it is, how it moved, what the model expects at every horizon, and how it did before. */
export function PixelPanel({ d, places, hotspotOf, modelLabel, baselineName, band, isB, bNote, disclaimer, attribution, onClose }: Props) {
  const [tab, setTab] = useState<"forecast" | "backtest">("forecast");
  const [copied, setCopied] = useState(false);
  const [box, W] = useWidth();
  const f = d[tab];
  const where = useMemo(() => nearest(d.lon, d.lat, places), [d, places]);
  const moved = useMemo(() => { const v = d.history.disp_mm.filter((x): x is number => x !== null); return v.length ? v[v.length - 1] : null; }, [d]);
  const input = useMemo<ChartIn>(() => {
    const t = d.history.dates.map(toT);
    return { W, H: 200, t0: Math.max(t[0], t[t.length - 1] - 3 * 365.25 * 86_400_000), t, y: d.history.disp_mm, filled: d.history.filled, fc: toFc(f), obsLater: tab === "backtest", dash: tab === "forecast" ? "5 3" : "" };
  }, [d, f, tab, W]);
  const ch = (arr: (number | null)[] | undefined, j: number) => (f && arr && arr[j] !== null ? (arr[j] as number) - f.last_value_mm : null);
  const fc = d.forecast;
  const next = (j: number) => (fc && fc.model_mm[j] !== null ? (fc.model_mm[j] as number) - fc.last_value_mm : null);
  const trend = d.velocity_mm_yr <= -5 ? ["Sinking", "neg"] : d.velocity_mm_yr >= 5 ? ["Rising", "pos"] : ["Stable", "neu"];
  const split = d.split === "test" ? "held-out test block" : d.split === "val" ? "validation block" : "training block";
  const csv = useMemo(() => URL.createObjectURL(new Blob([csvFor(d, disclaimer, attribution)], { type: "text/csv" })), [d, disclaimer, attribution]);
  useEffect(() => () => URL.revokeObjectURL(csv), [csv]);
  const share = () => {
    const url = `${location.origin}${location.pathname}#map/${d.area}/${d.pixel_id}`;
    navigator.clipboard?.writeText(url).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1600); }).catch(() => {});
  };
  const errs = tab === "backtest" && f ? f.dates.map((_, j) => {
    const o = f.observed_mm?.[j], m = f.model_mm[j], b = f.baseline_mm[j];
    return o == null || m == null || b == null ? null : { m: Math.abs(m - o), b: Math.abs(b - o) };
  }) : [];
  const wins = errs.filter((e) => e && e.m < e.b).length, scored = errs.filter(Boolean).length;

  return (
    <div className="card px-panel">
      <div className="px-head">
        <div>
          <div className="card-title">Pixel {d.area}/{d.pixel_id}</div>
          <div className="px-sub">{where}{hotspotOf ? ` · in ${hotspotOf}` : ""} · {d.lat.toFixed(4)}° N, {d.lon.toFixed(4)}° E</div>
        </div>
        <div className="px-actions">
          <button className="btn icon-sm" onClick={share} aria-label="Copy a link to this pixel" title={copied ? "Link copied" : "Copy link"}><Icon n={copied ? "check" : "link"} s={18} /></button>
          <a className="btn icon-sm" href={csv} download={`cryon_pixel_${d.area}_${d.pixel_id}.csv`} aria-label="Download this pixel as CSV" title="Download CSV"><Icon n="download" s={18} /></a>
          <button className="btn icon-sm" onClick={onClose} aria-label="Close pixel details" title="Close"><Icon n="close" s={18} /></button>
        </div>
      </div>
      <div className="px-tags">
        <span className={`tag ${trend[1]}`}>{trend[0]}</span>
        <span className="tag"><Q3 q={d.quality_flag} h={9} />{d.quality_flag} quality</span>
        {d.reliable && <span className="tag ok">reliable</span>}
        <span className="tag dim">{split}</span>
      </div>
      <div className="px-kpis">
        <div><span>Velocity</span><b className={d.velocity_mm_yr < 0 ? "neg" : "pos"}>{fmtV(d.velocity_mm_yr)}</b><small>mm/yr</small></div>
        <div><span>Moved since 2017</span><b>{mm(moved)}</b><small>mm</small></div>
        <div><span>Next 12 days</span><b>{mm(next(0))}</b><small>mm forecast</small></div>
        <div><span>Next {fc ? days(fc.horizons[fc.horizons.length - 1]) : "180 days"}</span><b>{mm(fc ? next(fc.horizons.length - 1) : null)}</b><small>mm forecast</small></div>
      </div>
      <div role="tablist" className="seg segbox px-tabs">
        <span className="seg-pill" aria-hidden style={{ left: tab === "forecast" ? 4 : "50%", width: "calc(50% - 4px)", background: "var(--primary)" }} />
        <button role="tab" aria-selected={tab === "forecast"} aria-checked={tab === "forecast"} className="btn" onClick={() => setTab("forecast")}>Forecast</button>
        <button role="tab" aria-selected={tab === "backtest"} aria-checked={tab === "backtest"} className="btn" onClick={() => setTab("backtest")}>How it did before</button>
      </div>
      <div ref={box}>{f ? <Chart W={W} H={200} input={input} /> : null}</div>
      {f ? (
        <>
          <table className="fc-table">
            <thead><tr><th>Ahead</th><th>Date</th><th>LSTM</th><th>90 % range</th><th>Baseline</th>{tab === "backtest" && <th>Actual</th>}</tr></thead>
            <tbody>
              {f.dates.map((t, j) => {
                const e = errs[j];
                return (
                  <tr key={t}>
                    <td>{days(f.horizons[j])}</td><td>{t}</td>
                    <td className={e ? (e.m < e.b ? "win" : "lose") : "strong"}>{mm(ch(f.model_mm, j))}</td>
                    <td className="dim">{mm(ch(f.lo_mm, j))} … {mm(ch(f.hi_mm, j))}</td>
                    <td className="dim">{mm(ch(f.baseline_mm, j))}</td>
                    {tab === "backtest" && <td className="strong">{mm(ch(f.observed_mm ?? [], j))}</td>}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="px-note">
            {tab === "forecast"
              ? `Change in mm from the last pass (${f.origin_date}), along the line of sight. The range covers 90 % of the model's validation errors in Area ${d.area} (±${band.slice(0, 3).map((x) => x.toFixed(1)).join(", ")} mm at 12–36 days).`
              : `What the model would have said on ${f.origin_date}, then what happened. ${scored ? `The LSTM was closer than the baseline at ${wins} of ${scored} horizons for this pixel.` : ""}`}
          </p>
        </>
      ) : (
        <p className="px-note">No {tab === "forecast" ? "forecast" : "backtest"} for this pixel: too many missing or filled passes in its 30‑pass input window.</p>
      )}
      {isB && <p className="px-note b-note"><Icon n="swap_horiz" s={16} />{bNote}</p>}
      <dl className="px-meta">
        <dt>Model</dt><dd>{modelLabel}</dd><dt>Baseline</dt><dd>{baselineName}</dd><dt>Data</dt><dd>{d.history.dates[0]} → {d.history.dates[d.history.dates.length - 1]}, 12‑day passes</dd>
      </dl>
    </div>
  );
}
