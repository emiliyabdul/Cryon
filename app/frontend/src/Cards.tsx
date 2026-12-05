import type { ReactNode } from "react";
import { Chart } from "./Chart";
import { toFc, type ChartIn } from "./lib/chart";
import { fmtMM, fmtV, QN, toT, vColor, type Theme } from "./lib/colors";
import { histogram, spark } from "./lib/util";
import type { AreaResult, GroupSeries, Hotspot, PixelDetail, RankRow, VStats } from "./types";

const ms = (name: string, size: number, extra?: React.CSSProperties) => (
  <span className="ms" style={{ fontSize: size, ...extra }}>{name}</span>
);
export const Icon = ({ n, s = 18, style }: { n: string; s?: number; style?: React.CSSProperties }) => ms(n, s, style);

export function Q3({ q, h = 11 }: { q: "high" | "medium" | "low" | string; h?: number }) {
  const n = QN[q as keyof typeof QN] ?? 1;
  const hs = [Math.round(h * 0.45), Math.round(h * 0.72), h];
  return (
    <span aria-label={`${q} quality`} className="q3" style={{ height: h }}>
      {hs.map((x, i) => <i key={i} className={i < n ? "on" : ""} style={{ height: x }} />)}
    </span>
  );
}

const Kpi = ({ l, v, u, c }: { l: string; v: string; u?: string; c?: string }) => (
  <div className="kpi"><span>{l}</span><span style={{ fontSize: 16, fontWeight: 600, color: c }}>{v}</span>{u && <span style={{ fontSize: 10, color: "var(--text-3)" }}>{u}</span>}</div>
);
const vcol = (v: number) => (v < 0 ? "var(--neg)" : "var(--pos)");

function Hist({ vs, theme, mean }: { vs: number[]; theme: Theme; mean?: number }) {
  const { bins, max } = histogram(vs);
  return (
    <div style={{ position: "relative", height: mean !== undefined ? 84 : 72, display: "flex", alignItems: "flex-end", gap: 2 }}>
      {bins.map((b, i) => (
        <div key={i} title={`${b.lo} to ${b.lo + 2} mm/yr: ${b.n} px`} style={{ flex: 1, height: `${(b.n / max) * 100}%`, minHeight: b.n ? 2 : 0, background: vColor(b.lo + 1, theme), borderRadius: 3 }} />
      ))}
      {mean !== undefined && (
        <>
          <div style={{ position: "absolute", left: `${((mean + 30) / 44) * 100}%`, top: 0, bottom: 0, borderLeft: "1.5px dashed var(--text)" }} />
          <span style={{ position: "absolute", left: `${((mean + 30) / 44) * 100}%`, top: -2, transform: "translateX(6px)", fontSize: 11, fontWeight: 500 }}>mean {fmtV(mean)}</span>
        </>
      )}
    </div>
  );
}
const Ticks = () => <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--text-3)" }}>{["−30", "−20", "−10", "0", "+10"].map((t) => <span key={t}>{t}</span>)}</div>;

/* ---- ranking (under the navigation, design option 0a) ---- */
export function RankingCard({ area, rows, sel, theme, csv, onPick }: { area: string; rows: RankRow[]; sel: number | null; theme: Theme; csv: string; onPick: (id: number) => void }) {
  return (
    <section aria-label="Fastest-moving reliable pixels" style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column", borderRadius: 14, background: "var(--panel)", boxShadow: "var(--shadow)", overflow: "hidden" }}>
      <div style={{ flex: "none", display: "flex", flexDirection: "column", gap: 2, padding: "12px 14px 8px" }}>
        <span style={{ fontSize: 13, fontWeight: 600 }}>Fastest-moving reliable pixels</span>
        <span style={{ fontSize: 11, color: "var(--text-3)" }}>Area {area} · ranked by |velocity|</span>
      </div>
      <div style={{ flex: "none", display: "grid", gridTemplateColumns: "18px 1fr auto 22px", gap: 8, padding: "0 14px 6px", fontSize: 10, color: "var(--text-3)" }}><span>#</span><span>Pixel</span><span>mm/yr</span><span>Q</span></div>
      <div style={{ flex: 1, minHeight: 0, overflow: "auto", padding: "0 6px" }}>
        {rows.map((r, i) => {
          const on = r.pixel_id === sel, go = () => onPick(r.pixel_id);
          return (
            <div key={r.pixel_id} role="button" tabIndex={0} aria-pressed={on} onClick={go} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }}
              className="hv fc" style={{ display: "grid", gridTemplateColumns: "18px 1fr auto 22px", alignItems: "center", gap: 8, height: 30, padding: "0 8px", borderRadius: 8, background: on ? "var(--active)" : "transparent", fontSize: 12, cursor: "pointer" }}>
              <span style={{ fontSize: 11, color: "var(--text-3)" }}>{i + 1}</span>
              <span style={{ fontWeight: on ? 600 : 400 }}>{area}/{r.pixel_id}</span>
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}><span style={{ width: 7, height: 7, borderRadius: "50%", background: vColor(r.velocity_mm_yr, theme) }} />{fmtV(r.velocity_mm_yr)}</span>
              <Q3 q={r.quality_flag} />
            </div>
          );
        })}
      </div>
      <a href={csv} download className="hv" style={{ flex: "none", display: "flex", alignItems: "center", justifyContent: "space-between", height: 40, padding: "0 14px", borderTop: "1px solid var(--border)", fontSize: 12, fontWeight: 500, textDecoration: "none" }}>Download CSV (top 100){ms("download", 16)}</a>
    </section>
  );
}

export const CardShell = ({ children, gap = 0, pad }: { children: ReactNode; gap?: number; pad?: string }) => (
  <div className="card" style={{ maxHeight: "100%", display: "grid", alignContent: "start", gap, padding: pad, overflow: "auto" }}>{children}</div>
);

/* ---- overview (nothing selected) ---- */
export function OverviewCard({ area, areaName, vs, nPx, hotspots, theme, onHotspot, onAllHotspots }: {
  area: string; areaName: string; vs: number[]; nPx: number; hotspots: Hotspot[]; theme: Theme; onHotspot: (k: number) => void; onAllHotspots: () => void;
}) {
  const sub = vs.filter((v) => v <= -5).length, up = vs.filter((v) => v >= 5).length;
  return (
    <CardShell gap={16} pad="16px">
      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        <span style={{ fontSize: 12, color: "var(--text-3)" }}>Area {area} overview · {areaName}</span>
        <span style={{ fontSize: 15, fontWeight: 500, textWrap: "pretty" }}>Click a point on the map to see its history, backtest and forecast.</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
        <Kpi l="Pixels" v={String(nPx)} u={`${vs.length} reliable`} />
        <Kpi l="Subsiding" v={String(sub)} u="≤ −5 mm/yr" c="var(--neg)" />
        <Kpi l="Uplift" v={String(up)} u="≥ +5 mm/yr" c="var(--pos)" />
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}><span style={{ fontWeight: 600 }}>Velocity distribution</span><span style={{ color: "var(--text-3)" }}>reliable pixels · mm/yr</span></div>
        <Hist vs={vs} theme={theme} /><Ticks />
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        <div style={{ display: "flex", justifyContent: "space-between", paddingBottom: 4, fontSize: 12 }}><span style={{ fontWeight: 600 }}>Top hotspots</span><button className="btn" onClick={onAllHotspots} style={{ padding: 0, fontSize: 12, color: "var(--text-3)" }}>View all</button></div>
        {hotspots.slice(0, 3).map((h) => (
          <button key={h.key} className="btn hv" onClick={() => onHotspot(h.key)} style={{ gap: 10, height: 36, padding: "0 8px", margin: "0 -8px", borderRadius: 10, textAlign: "left", justifyContent: "flex-start" }}>
            <span style={{ width: 8, height: 8, borderRadius: "50%", background: vColor(h.stats.mean * 1.3, theme) }} /><span style={{ fontSize: 11, color: "var(--text-3)" }}>{h.id}</span><span style={{ fontWeight: 500 }}>{h.name}</span>
            <span style={{ marginLeft: "auto", fontSize: 12 }}>{fmtV(h.stats.mean)}</span>{ms("chevron_right", 16, { color: "var(--text-3)" })}
          </button>
        ))}
        {!hotspots.length && <span style={{ fontSize: 12, color: "var(--text-3)" }}>No hotspots in this area.</span>}
      </div>
      <span style={{ fontSize: 11, color: "var(--text-3)" }}>Tip: press ⌘K to search a place, pixel number or coordinates.</span>
    </CardShell>
  );
}

/* ---- pixel ---- */
export function PixelCard({ d, tab, setTab, hotspotOf, period, modelLabel, band, backtestLabel, isB, bNote, onClose }: {
  d: PixelDetail; tab: "backtest" | "forecast"; setTab: (t: "backtest" | "forecast") => void; hotspotOf: string | null; period: string;
  modelLabel: string; band: number[]; backtestLabel: string; isB: boolean; bNote: string; onClose: () => void;
}) {
  const f = d[tab];
  const t = d.history.dates.map(toT);
  const t0 = Math.max(t[0], t[t.length - 1] - 3 * 365.25 * 86_400_000);
  const fc = toFc(f);
  const input: ChartIn = { W: 312, H: 190, t0, t, y: d.history.disp_mm, filled: d.history.filled, fc, obsLater: tab === "backtest", dash: tab === "forecast" ? "5 3" : "" };
  const qn = QN[d.quality_flag as keyof typeof QN] ?? 1;
  const split = d.split === "test" ? "Held-out block" : d.split === "val" ? "Validation block" : "Training block";
  const b = band.slice(0, 3).map((x) => x.toFixed(1));
  const tooltip = (c: ReturnType<typeof import("./lib/chart").chart>, i: number) => {
    const hp = c.hpts[i], rows: { k: string; v: string; c: string }[] = [];
    if (hp.hi !== undefined && d.history.disp_mm[hp.hi] !== null) rows.push({ k: d.history.filled[hp.hi] ? "observed (filled)" : "observed", v: fmtMM(d.history.disp_mm[hp.hi]!), c: "var(--obs)" });
    if (hp.fj !== undefined && f) {
      const j = hp.fj;
      rows.push({ k: `model, step ${f.horizons[j]}`, v: f.model_mm[j] === null ? "n/a" : fmtMM(f.model_mm[j]!), c: "var(--fc)" });
      rows.push({ k: "range", v: `${f.lo_mm[j]?.toFixed(1)} to ${f.hi_mm[j]?.toFixed(1)}`, c: "var(--fc-band)" });
      rows.push({ k: "baseline", v: f.baseline_mm[j] === null ? "n/a" : fmtMM(f.baseline_mm[j]!), c: "var(--base)" });
      if (tab === "backtest" && f.observed_mm?.[j] != null) rows.push({ k: "observed later", v: fmtMM(f.observed_mm[j]!), c: "var(--obs)" });
    }
    return rows;
  };
  const legend = (el: ReactNode, text: string) => <span style={{ display: "flex", alignItems: "center", gap: 5 }}>{el}{text}</span>;
  return (
    <CardShell>
      <div style={{ display: "flex", flexDirection: "column", gap: 4, padding: "14px 16px 10px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ padding: "1px 8px", borderRadius: 999, border: `1px ${d.split === "test" ? "dashed" : "solid"} var(--border-2)`, fontSize: 11, color: "var(--text-2)" }}>{split}</span>
          {d.reliable && <span style={{ padding: "1px 8px", borderRadius: 999, background: "var(--sel-soft)", color: "var(--sel)", fontSize: 11, fontWeight: 500 }}>reliable</span>}
          <button className="btn hv" onClick={onClose} aria-label="Close pixel details" style={{ marginLeft: "auto", width: 24, height: 24, borderRadius: "50%", color: "var(--text-3)" }}>{ms("close", 17)}</button>
        </div>
        <span style={{ fontSize: 15, fontWeight: 600 }}>Pixel {d.area}/{d.pixel_id}</span>
        <span style={{ fontSize: 12, color: "var(--text-3)" }}>{hotspotOf ? `In ${hotspotOf} · ` : ""}{d.lat.toFixed(4)}° N, {d.lon.toFixed(4)}° E</span>
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: "0 16px 14px" }}>
        <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between" }}>
          <span style={{ fontSize: 28, fontWeight: 600, letterSpacing: "-0.03em", color: vcol(d.velocity_mm_yr) }}>{fmtV(d.velocity_mm_yr)}<span style={{ marginLeft: 4, fontSize: 12, fontWeight: 400, letterSpacing: 0, color: "var(--text-3)" }}>mm/yr LOS</span></span>
          <span style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--text-2)" }}><Q3 q={d.quality_flag} />{d.quality_flag} quality</span>
        </div>
        <div role="tablist" className="seg" style={{ padding: 3, borderRadius: 999, background: "var(--hover)" }}>
          <span className="seg-pill" aria-hidden style={{ width: "calc(50% - 3px)", background: "var(--panel)", boxShadow: "0 1px 2px rgba(0,0,0,0.1)", transform: tab === "forecast" ? "translateX(100%)" : "none" }} />
          {(["backtest", "forecast"] as const).map((k) => (
            <button key={k} role="tab" aria-selected={tab === k} className="btn" onClick={() => setTab(k)} style={{ flex: 1, height: 28, borderRadius: 999, fontWeight: 500, color: tab === k ? "var(--text)" : "var(--text-2)" }}>
              {k === "backtest" ? "Historical backtest" : "Forecast"}
            </button>
          ))}
        </div>
        {f ? (
          <>
            <Chart W={312} H={190} input={input} tooltip={tooltip} />
            <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 12px", fontSize: 11, color: "var(--text-2)" }}>
              {legend(<span style={{ width: 12, height: 2, background: "var(--obs)" }} />, "observed (LOS)")}
              {legend(<span style={{ width: 7, height: 7, borderRadius: "50%", border: "1.2px solid var(--base)" }} />, "filled (carried forward)")}
              {legend(<span style={{ width: 12, height: 2, background: "var(--fc)" }} />, modelLabel)}
              {legend(<span style={{ width: 12, height: 8, background: "var(--fc-band)" }} />, "90% range")}
              {legend(<span style={{ width: 12, borderTop: "2px dotted var(--base)" }} />, "baseline")}
              {tab === "backtest" && legend(<span style={{ width: 7, height: 7, background: "var(--obs)", transform: "rotate(45deg)" }} />, "observed later")}
            </div>
            <p style={{ margin: 0, fontSize: 12, color: "var(--text-2)", textWrap: "pretty" }}>
              {tab === "backtest"
                ? `Historical backtest from ${f.origin_date}: what the model would have forecast on that date, compared with what was observed afterwards (diamonds).`
                : `Forecast from ${f.origin_date} by the ${modelLabel}; the shaded range covers 90% of its validation errors in Area ${d.area} (±${b[0]}, ${b[1]}, ${b[2]} mm at steps 1–3).`}
            </p>
          </>
        ) : (
          <div role="note" style={{ display: "flex", gap: 8, padding: "10px 12px", borderRadius: 12, background: "var(--panel-2)", fontSize: 12, color: "var(--text-2)" }}>
            {ms("info", 18, { color: "var(--text-3)" })}
            <span><strong style={{ fontWeight: 600, color: "var(--text)" }}>No {tab === "backtest" ? backtestLabel : "forecast"}: insufficient valid data.</strong> This pixel has too many missing or filled steps in the 30-step input window.</span>
          </div>
        )}
        {isB && <div style={{ display: "flex", gap: 8, padding: "8px 10px", borderRadius: 12, background: "var(--panel-2)", fontSize: 12, color: "var(--text-2)" }}>{ms("swap_horiz", 16)}{bNote}</div>}
      </div>
      <div style={{ display: "flex", flexDirection: "column", padding: "6px 0", borderTop: "1px solid var(--border)" }}>
        {[["calendar_month", "Data period", period], ["neurology", "Model", modelLabel], ["straighten", "Baseline", "Ridge regression"], ["timeline", "Steps", "1, 2, 3, 8, 15 × 12 days"]].map(([, k, v]) => (
          <div key={k} style={{ display: "flex", alignItems: "center", gap: 10, height: 30, padding: "0 16px", fontSize: 12 }}><span style={{ width: 84, color: "var(--text-3)" }}>{k}</span><span>{v}</span></div>
        ))}
      </div>
      <span hidden>{qn}</span>
    </CardShell>
  );
}

/* ---- hotspots ---- */
export function HotspotsList({ area, list, total, filter, setFilter, theme, onPick }: {
  area: string; list: Hotspot[]; total: number; filter: string; setFilter: (f: string) => void; theme: Theme; onPick: (k: number) => void;
}) {
  return (
    <CardShell>
      <div style={{ display: "flex", flexDirection: "column", gap: 10, padding: "14px 14px 10px" }}>
        <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between" }}><span style={{ fontSize: 15, fontWeight: 600 }}>Hotspots</span><span style={{ fontSize: 12, color: "var(--text-3)" }}>{total} clusters · Area {area}</span></div>
        <div style={{ display: "flex", padding: 3, borderRadius: 999, background: "var(--hover)" }}>
          {["All", "Subsiding", "Uplift"].map((l) => (
            <button key={l} className="btn" onClick={() => setFilter(l)} style={{ flex: 1, height: 26, borderRadius: 999, fontWeight: 500, background: filter === l ? "var(--panel)" : "transparent", color: filter === l ? "var(--text)" : "var(--text-2)", boxShadow: filter === l ? "0 1px 2px rgba(0,0,0,0.08)" : "none" }}>{l}</button>
          ))}
        </div>
      </div>
      <div style={{ display: "flex", flexDirection: "column", padding: "0 6px 6px" }}>
        {list.map((h) => {
          const col = vColor(h.stats.mean * 1.3, theme);
          return (
            <button key={h.key} className="btn hv fc" onClick={() => onPick(h.key)} style={{ width: "100%", gap: 12, padding: 10, borderRadius: 12, textAlign: "left", justifyContent: "flex-start" }}>
              <span style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 2 }}>
                <span style={{ display: "flex", alignItems: "baseline", gap: 8 }}><span style={{ fontSize: 11, color: "var(--text-3)" }}>{h.id}</span><span style={{ fontWeight: 500 }}>{h.name}</span></span>
                <span style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 12, color: "var(--text-3)" }}>
                  <span style={{ display: "flex", alignItems: "center", gap: 5, color: "var(--text)" }}><span style={{ width: 7, height: 7, borderRadius: "50%", background: col }} />{fmtV(h.stats.mean)} mm/yr</span><span>{h.km2.toFixed(1)} km²</span><span>{h.stats.n} px</span>
                </span>
              </span>
              <svg width={52} height={22} style={{ flex: "none", overflow: "visible" }}><path d={spark(h.series?.mean_mm ?? [], 56, 24)} fill="none" stroke={col} strokeWidth={1.6} /></svg>
            </button>
          );
        })}
        {!list.length && <div style={{ padding: 16, color: "var(--text-3)" }}>No hotspots found.</div>}
      </div>
      <div style={{ padding: "10px 16px 14px", fontSize: 11, color: "var(--text-3)" }}>Reliable pixels with |v| ≥ 5 mm/yr, grouped within each zone.</div>
    </CardShell>
  );
}

function groupChart(s: GroupSeries | null, W: number, H: number, nowT: number | null): ChartIn {
  const t = (s?.dates ?? []).map(toT);
  const t0 = t.length ? Math.max(t[0], t[t.length - 1] - 3 * 365.25 * 86_400_000) : 0;
  return { W, H, t0, t, y: s?.mean_mm ?? [], iqr: s ? { lo: s.lo_mm, hi: s.hi_mm } : undefined, fc: toFc(s?.forecast ?? null), nowT, dash: "5 3" };
}

export function HotspotCard({ h, theme, area, onBack, onMember, modelLabel }: { h: Hotspot; theme: Theme; area: string; onBack: () => void; onMember: (id: number) => void; modelLabel: string }) {
  const up = h.kind === "Uplift";
  return (
    <CardShell>
      <div style={{ display: "flex", flexDirection: "column", gap: 4, padding: "12px 16px 10px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button className="btn" onClick={onBack} style={{ gap: 2, height: 26, padding: "0 8px 0 4px", borderRadius: 999, background: "var(--hover)", fontSize: 12 }}>{ms("chevron_left", 17)}All hotspots</button>
          <span style={{ marginLeft: "auto", padding: "1px 8px", borderRadius: 999, background: up ? "rgba(33,102,172,0.12)" : "rgba(178,24,43,0.10)", color: up ? "var(--pos)" : "var(--neg)", fontSize: 11, fontWeight: 500 }}>{h.kind}</span>
        </div>
        <span style={{ marginTop: 4, fontSize: 15, fontWeight: 600 }}>{h.id} · {h.name}</span>
        <span style={{ fontSize: 12, color: "var(--text-3)" }}>{h.lat.toFixed(4)}° N, {h.lon.toFixed(4)}° E · radius {h.radKm.toFixed(1)} km</span>
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: "0 16px 12px" }}>
        <span style={{ fontSize: 28, fontWeight: 600, letterSpacing: "-0.03em", color: vcol(h.stats.mean) }}>{fmtV(h.stats.mean)}<span style={{ marginLeft: 4, fontSize: 12, fontWeight: 400, letterSpacing: 0, color: "var(--text-3)" }}>mm/yr mean</span></span>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
          {[["Peak", fmtV(h.stats.mean < 0 ? h.stats.min : h.stats.max)], ["Area", h.km2.toFixed(1) + " km²"], ["Pixels", String(h.stats.n)]].map(([l, v]) => (
            <div key={l} className="kpi"><span>{l}</span><span style={{ fontSize: 14, fontWeight: 600 }}>{v}</span></div>
          ))}
        </div>
        {h.series ? <Chart W={312} H={160} input={groupChart(h.series, 312, 160, null)} /> : null}
        <p style={{ margin: 0, fontSize: 12, color: "var(--text-2)", textWrap: "pretty" }}>
          Mean of {h.stats.n} reliable pixels; the blue band is the middle 50%.{h.series?.forecast ? ` Forecast from ${h.series.forecast.origin_date} by the ${modelLabel}; the range is the mean of its members' 90% validation-error ranges.` : ""}
        </p>
      </div>
      <div style={{ display: "flex", flexDirection: "column", padding: "0 6px 10px" }}>
        <span style={{ padding: "4px 10px 6px", fontSize: 12, fontWeight: 600 }}>Fastest members</span>
        {h.members.slice(0, 5).map((m) => (
          <button key={m.id} className="btn hv fc" onClick={() => onMember(m.id)} style={{ gap: 10, height: 32, padding: "0 10px", borderRadius: 10, textAlign: "left", fontSize: 12, justifyContent: "flex-start" }}>
            <span style={{ width: 7, height: 7, borderRadius: "50%", background: vColor(m.v, theme) }} /><span style={{ fontWeight: 500 }}>{area}/{m.id}</span><span style={{ color: "var(--text-3)" }}>{m.quality}</span>
            <span style={{ marginLeft: "auto" }}>{fmtV(m.v)}</span>{ms("chevron_right", 16, { color: "var(--text-3)" })}
          </button>
        ))}
      </div>
    </CardShell>
  );
}

/* ---- area analysis ---- */
export function AreaCard({ name, sub, res, relVs, theme, nowT, csv, onRedraw, onReset }: {
  name: string; sub: string; res: AreaResult | null; relVs: number[]; theme: Theme; nowT: number | null; csv: string; onRedraw: () => void; onReset: () => void;
}) {
  const S: VStats | null = res?.stats ?? null;
  const subPct = Math.round((relVs.filter((v) => v <= -5).length / Math.max(1, relVs.length)) * 100);
  return (
    <CardShell gap={14} pad="14px 16px 16px">
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 12 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}><span style={{ fontSize: 15, fontWeight: 600 }}>{name}</span><span style={{ fontSize: 12, color: "var(--text-3)" }}>{sub}</span></div>
        <button className="btn" onClick={onRedraw} style={{ gap: 4, height: 28, padding: "0 10px", borderRadius: 999, background: "var(--hover)" }}>{ms("edit", 16)}Redraw</button>
      </div>
      {!S ? <div style={{ color: "var(--text-3)" }}>Computing…</div> : S.n === 0 ? (
        <div role="note" style={{ padding: "10px 12px", borderRadius: 12, background: "var(--panel-2)", fontSize: 12, color: "var(--text-2)" }}>No pixels inside this polygon. Draw a larger area or move it over the data.</div>
      ) : (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
            <Kpi l="Area" v={res!.km2.toFixed(1)} u="km²" />
            <Kpi l="Pixels" v={String(S.n)} u={`${S.rel} reliable`} />
            <Kpi l="Mean" v={fmtV(S.mean)} u="mm/yr" c={vcol(S.mean)} />
            <Kpi l="Fastest 5%" v={fmtV(S.p05)} u="mm/yr or faster" />
            <Kpi l="Peak" v={fmtV(S.min)} u="mm/yr" />
            <Kpi l="Subsiding" v={`${subPct}%`} u="≤ −5 mm/yr" />
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}><span style={{ fontWeight: 600 }}>Velocity distribution</span><span style={{ color: "var(--text-3)" }}>reliable · mm/yr</span></div>
            <Hist vs={relVs} theme={theme} mean={S.mean} /><Ticks />
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}><span style={{ fontWeight: 600 }}>Area mean, cumulative</span><span style={{ color: "var(--text-3)" }}>mm LOS</span></div>
            {res?.series && <Chart W={300} H={140} input={groupChart(res.series, 300, 140, nowT)} showOrigin={false} />}
            <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 12px", fontSize: 11, color: "var(--text-2)" }}>
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}><span style={{ width: 12, height: 2, background: "var(--obs)" }} />mean</span>
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}><span style={{ width: 12, height: 8, background: "var(--sel-soft)" }} />middle 50%</span>
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}><span style={{ width: 12, borderTop: "2px dashed var(--fc)" }} />forecast, 90% range</span>
            </div>
          </div>
        </>
      )}
      <div style={{ display: "flex", gap: 8 }}>
        <button className="btn" onClick={onReset} style={{ flex: 1, height: 34, borderRadius: 999, background: "var(--hover)", fontWeight: 500 }}>Reset</button>
        <a href={csv} download className="btn" style={{ flex: 1, height: 34, gap: 6, borderRadius: 999, background: "var(--accent)", color: "var(--accent-ink)", fontWeight: 500, textDecoration: "none" }}>Pixels CSV</a>
      </div>
    </CardShell>
  );
}
export { spark };
