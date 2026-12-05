import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { api } from "./api";
import { AreaCard, HotspotCard, HotspotsList, Icon, OverviewCard, PixelCard, Q3, RankingCard } from "./Cards";
import { MapView, type HotRing, type MapHandle } from "./MapView";
import { CUM_DIV, DAY, fmtV, GRAD, iso, toT, vColor, type Theme } from "./lib/colors";
import { gridSpacingDeg, reducedMotion } from "./lib/util";
import type { AreaResult, Hotspot, Meta, PixelDetail, Pixels, RankRow } from "./types";

type Page = "map" | "hotspots" | "areas";
interface Cum { data: Int16Array; rows: number; cols: number }
interface PalItem { icon: string; label: string; right: string; run: () => void }

const iconBtn: React.CSSProperties = { width: 32, height: 32, borderRadius: 8 };
const glass: React.CSSProperties = { background: "var(--glass)", boxShadow: "var(--shadow)", backdropFilter: "blur(10px)" };

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [theme, setTheme] = useState<Theme>(() => (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  const [page, setPage] = useState<Page>("map");
  const [area, setAreaState] = useState("A");
  const [sel, setSel] = useState<number | null>(null);
  const [tab, setTab] = useState<"backtest" | "forecast">("backtest");
  const [mode, setMode] = useState<"velocity" | "cumulative">("velocity");
  const [epoch, setEpoch] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [reliableOnly, setReliableOnly] = useState(false);
  const [navOpen, setNavOpen] = useState(true);
  const [banner, setBanner] = useState(true);
  const [hsKey, setHsKey] = useState<number | null>(null);
  const [hsFilter, setHsFilter] = useState("All");
  const [poly, setPoly] = useState<[number, number][] | null>(null);
  const [drawPts, setDrawPts] = useState<[number, number][] | null>(null);
  const [areaRes, setAreaRes] = useState<AreaResult | null>(null);
  const [q, setQ] = useState("");
  const [palette, setPalette] = useState(false);
  const [pi, setPi] = useState(0);
  const [hover, setHover] = useState<{ id: number; x: number; y: number } | null>(null);

  const [pixelsBy, setPixelsBy] = useState<Record<string, Pixels>>({});
  const [cumBy, setCumBy] = useState<Record<string, Cum>>({});
  const [hsBy, setHsBy] = useState<Record<string, Hotspot[]>>({});
  const [rankBy, setRankBy] = useState<Record<string, RankRow[]>>({});
  const [detail, setDetail] = useState<PixelDetail | null>(null);
  const map = useRef<MapHandle>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const fail = (e: unknown) => setError(String(e));
  /** Theme change as one crossfade of the whole page (View Transitions), instant where unsupported or reduced motion. */
  const switchTheme = (next: Theme) => {
    const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
    if (!doc.startViewTransition || reducedMotion()) return setTheme(next);
    doc.startViewTransition(() => flushSync(() => setTheme(next)));
  };

  useEffect(() => { api.meta().then((m) => { setMeta(m); setBanner(m.synthetic); }).catch(fail); }, []);
  useEffect(() => {
    if (!meta || pixelsBy[area]) return;
    api.pixels(area).then((p) => setPixelsBy((s) => ({ ...s, [area]: p }))).catch(fail);
    api.cumulative(area).then((c) => setCumBy((s) => ({ ...s, [area]: c }))).catch(fail);
    api.hotspots(area).then((h) => setHsBy((s) => ({ ...s, [area]: h }))).catch(fail);
    api.ranking(area).then((r) => setRankBy((s) => ({ ...s, [area]: r }))).catch(fail);
  }, [meta, area, pixelsBy]);
  useEffect(() => {
    if (sel === null) { setDetail(null); return; }
    let live = true;
    api.pixel(area, sel).then((d) => live && setDetail(d)).catch(fail);
    return () => { live = false; };
  }, [sel, area]);

  const px = pixelsBy[area] ?? null, cum = cumBy[area] ?? null, hs = hsBy[area] ?? [], rank = rankBy[area] ?? [];
  const am = meta?.places[area];
  const ep = meta?.epochs[area];
  const n = ep?.n ?? 1;
  const epIdx = epoch === null ? n - 1 : Math.max(0, Math.min(n - 1, epoch));
  const epochT = ep ? toT(ep.start) + epIdx * (meta?.step_days ?? 12) * DAY : 0;
  const idIndex = useMemo(() => new Map((px?.id ?? []).map((id, i) => [id, i])), [px]);

  /* ---- colour values ---- */
  const values = useMemo(() => {
    if (!px) return null;
    const out = new Float32Array(px.id.length);
    if (mode === "velocity" || !cum) { for (let i = 0; i < out.length; i++) out[i] = px.v[i]; return out; }
    for (let i = 0; i < out.length; i++) {
      const raw = cum.data[i * cum.cols + Math.min(epIdx, cum.cols - 1)];
      out[i] = raw === -32768 ? 0 : raw / 10 / CUM_DIV;
    }
    return out;
  }, [px, cum, mode, epIdx]);
  const spacing = useMemo(() => (px ? gridSpacingDeg(px) : 0.003), [px]);

  /* ---- playback ---- */
  const speedRef = useRef(speed); speedRef.current = speed;
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      setEpoch((e) => {
        const next = Math.min(n - 1, (e ?? 0) + speedRef.current);
        if (next >= n - 1) setPlaying(false);
        return next;
      });
    }, 110);
    return () => clearInterval(t);
  }, [playing, n]);
  const play = () => {
    if (playing) return setPlaying(false);
    setMode("cumulative");
    setEpoch((e) => (e === null || e >= n - 1 ? 0 : e));
    setPlaying(true);
  };
  const track = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const scrub = (e: React.PointerEvent) => {
    const rc = track.current!.getBoundingClientRect();
    setEpoch(Math.round(Math.max(0, Math.min(1, (e.clientX - rc.left) / rc.width)) * (n - 1)));
    setMode("cumulative");
  };

  /* ---- navigation / selection ---- */
  const setArea = (a: string) => {
    if (a === area) return;
    setPlaying(false); setSel(null); setHsKey(null); setEpoch(null); setPalette(false); setAreaRes(null); setAreaState(a);
    setPoly(meta?.places[a].poly ?? null);
  };
  const goPage = (p: Page) => { setPage(p); setPalette(false); setDrawPts(null); if (p !== "map") setSel(null); if (p !== "hotspots") setHsKey(null); };
  const select = (id: number) => { setPage("map"); setHsKey(null); setSel(id); setPalette(false); };
  const flyToPixel = (id: number) => { const i = idIndex.get(id); if (i !== undefined && px) map.current?.flyTo(px.lon[i], px.lat[i], 1.2); };

  /* ---- area polygon ---- */
  useEffect(() => { if (meta && !poly) setPoly(meta.places[area].poly); }, [meta, area, poly]);
  useEffect(() => {
    if (!poly || page !== "areas") return;
    let live = true;
    setAreaRes(null);
    api.area(area, poly).then((r) => live && setAreaRes(r)).catch(fail);
    return () => { live = false; };
  }, [poly, area, page]);
  const startDraw = () => { setPlaying(false); setDrawPts([]); setPalette(false); setSel(null); setPage((p) => (p === "hotspots" ? "map" : p)); };
  const onDrawClick = (lon: number, lat: number, closing: boolean) => {
    if (closing && drawPts) { setPoly(drawPts); setDrawPts(null); setPage("areas"); return; }
    setDrawPts((d) => [...(d ?? []), [lon, lat]]);
  };
  const areaCsv = useMemo(() => {
    if (!areaRes || !px) return "";
    const lines = ["# Cryon pixels inside the drawn area. Values are along the satellite line of sight (mm/yr).", "pixel_id,lon,lat,velocity_mm_yr,quality"];
    for (const id of areaRes.pixel_ids) { const i = idIndex.get(id)!; lines.push(`${id},${px.lon[i]},${px.lat[i]},${px.v[i]},${px.quality[i]}`); }
    return URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  }, [areaRes, px, idIndex]);
  const relVsIn = useMemo(() => (areaRes && px ? areaRes.pixel_ids.filter((id) => px.reliable[idIndex.get(id)!]).map((id) => px.v[idIndex.get(id)!]) : []), [areaRes, px, idIndex]);
  const relVsAll = useMemo(() => (px ? px.v.filter((_, i) => px.reliable[i]) : []), [px]);

  /* ---- map overlays ---- */
  const hsSel = page === "hotspots" && hsKey !== null ? hs.find((h) => h.key === hsKey) ?? null : null;
  const rings: HotRing[] = page === "hotspots" ? hs.map((h) => ({ key: h.key, lon: h.lon, lat: h.lat, radKm: h.radKm, label: `${h.id} · ${fmtV(h.stats.mean)}`, color: vColor(h.stats.mean * 1.3, theme), on: hsSel?.key === h.key })) : [];
  const fitBox = useMemo<[number, number, number, number] | null>(() => {
    if (page !== "areas" || !poly) {
      if (!px || !px.id.length) return null;
      const x0 = Math.min(...px.lon), x1 = Math.max(...px.lon), y0 = Math.min(...px.lat), y1 = Math.max(...px.lat);
      return [x0 - (x1 - x0) * 0.05, y0 - (y1 - y0) * 0.05, x1 + (x1 - x0) * 0.05, y1 + (y1 - y0) * 0.05];
    }
    const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const w = Math.max(0.3, Math.max(...xs) - Math.min(...xs)), h = Math.max(0.2, Math.max(...ys) - Math.min(...ys));
    return [cx - w * 0.8, cy - h * 0.8, cx + w * 0.8, cy + h * 0.8];
  }, [page, poly, px]);
  const fitKey = `${px ? 1 : 0}|${area}|${page === "areas" ? "areas:" + JSON.stringify(poly) : "map"}`;
  const tipPx = hover && px ? idIndex.get(hover.id) : undefined;

  /* ---- search palette ---- */
  const palItems = useMemo(() => {
    if (!meta || !px || !am) return [] as { title: string; items: PalItem[] }[];
    const groups: { title: string; items: PalItem[] }[] = [], qq = q.trim().toLowerCase();
    const m = qq.match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/);
    if (m) groups.push({ title: "Coordinates", items: [{ icon: "my_location", label: `${(+m[1]).toFixed(4)}° N, ${(+m[2]).toFixed(4)}° E`, right: "go to point", run: () => { setPalette(false); setPage("map"); map.current?.flyTo(+m[2], +m[1], 2.2); } }] });
    const places = am.places.filter((p) => !qq || p.name.toLowerCase().includes(qq)).slice(0, qq ? 5 : 3).map((p) => ({ icon: p.kind === "water" ? "water" : "location_on", label: p.name, right: `${p.lat.toFixed(2)}° N ${p.lon.toFixed(2)}° E`, run: () => { setPalette(false); map.current?.flyTo(p.lon, p.lat, 1.8); } }));
    if (places.length) groups.push({ title: `Places in Area ${area}`, items: places });
    const hsi = hs.filter((h) => !qq || h.name.toLowerCase().includes(qq) || h.id.toLowerCase().includes(qq)).slice(0, qq ? 4 : 2).map((h) => ({ icon: "bubble_chart", label: `${h.id} · ${h.name}`, right: `${fmtV(h.stats.mean)} mm/yr`, run: () => { setPalette(false); setPage("hotspots"); setHsKey(h.key); setSel(null); } }));
    if (hsi.length) groups.push({ title: "Hotspots", items: hsi });
    const ids = qq && /^\d+$/.test(qq) ? px.id.filter((id) => String(id).startsWith(qq)) : qq ? [] : rank.map((r) => r.pixel_id);
    const pxs = ids.slice(0, 3).map((id) => { const i = idIndex.get(id)!; return { icon: "adjust", label: `Pixel ${area}/${id}`, right: `${fmtV(px.v[i])} mm/yr`, run: () => { select(id); flyToPixel(id); } }; });
    if (pxs.length) groups.push({ title: qq ? "Pixels" : "Fastest reliable pixels", items: pxs });
    const other = area === "A" ? "B" : "A";
    const acts: PalItem[] = [
      { icon: "polyline", label: "Draw an area", right: "measure statistics", run: startDraw },
      { icon: "play_circle", label: "Play displacement timeline", right: "", run: () => { setPalette(false); play(); } },
      { icon: "swap_horiz", label: "Switch to Area " + other, right: meta.places[other].name, run: () => setArea(other) },
      { icon: theme === "dark" ? "light_mode" : "dark_mode", label: theme === "dark" ? "Use light theme" : "Use dark theme", right: "", run: () => { setPalette(false); switchTheme(theme === "dark" ? "light" : "dark"); } },
      { icon: "filter_alt", label: reliableOnly ? "Show all pixels" : "Show reliable pixels only", right: "", run: () => { setReliableOnly(!reliableOnly); setPalette(false); } },
    ].filter((x) => !qq || x.label.toLowerCase().includes(qq));
    if (acts.length) groups.push({ title: "Actions", items: acts });
    return groups;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta, px, am, hs, rank, q, area, theme, reliableOnly, idIndex]);
  const flat = palItems.flatMap((g) => g.items);

  const focusSearch = useCallback(() => { inputRef.current?.focus(); setPalette(true); setPi(0); }, []);
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); focusSearch(); }
      else if (e.key === "Escape") { setPalette(false); setDrawPts(null); inputRef.current?.blur(); }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [focusSearch]);
  const onQKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setPi((i) => Math.min(flat.length - 1, i + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setPi((i) => Math.max(0, i - 1)); }
    else if (e.key === "Enter") flat[pi]?.run();
  };

  if (error) return <div role="alert" style={{ padding: 32, fontFamily: "system-ui" }}>Could not load the demo data: {error}</div>;
  if (!meta || !am || !ep) return <div className="cr" data-theme={theme} style={{ display: "grid", placeItems: "center", color: "var(--text-3)" }}>Loading…</div>;

  const period = `${ep.start} → ${ep.end}`;
  const modelLabel = `${meta.model.type.toUpperCase()}, trained on Area ${meta.model.trained_on}`;
  const mapLeft = navOpen ? 248 : 24;
  const cumMode = mode === "cumulative";
  const hotspotOfPixel = sel !== null ? hs.find((h) => h.members.some((m) => m.id === sel)) : undefined;
  const fastest = relVsAll.length ? relVsAll.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0) : 0;
  const kpis = [
    { v: String(px?.id.length ?? 0), l: "pixels" }, { v: String(relVsAll.length), l: "reliable" },
    { v: fmtV(fastest), l: "fastest", c: fastest < 0 ? "var(--neg)" : "var(--pos)" }, { v: String(hs.length), l: "hotspots" },
  ];
  const navItems: [Page, string, string, string][] = [["map", "map", "Map", ""], ["hotspots", "bubble_chart", "Hotspots", String(hs.length)], ["areas", "polyline", "Area analysis", ""]];
  const themeBtn = <button className="btn hv" aria-label="Toggle theme" onClick={() => switchTheme(theme === "dark" ? "light" : "dark")} style={iconBtn}><Icon n={theme === "dark" ? "light_mode" : "dark_mode"} s={19} /></button>;
  const cardKey = `${area}|${page}|${page === "hotspots" ? hsKey ?? "list" : ""}|${page === "map" && detail && sel !== null ? detail.pixel_id : ""}`;
  const rightCard = (() => {
    if (!px) return null;
    if (page === "hotspots") {
      if (hsSel) return <HotspotCard h={hsSel} theme={theme} area={area} modelLabel={modelLabel} onBack={() => setHsKey(null)} onMember={select} />;
      const list = hs.filter((h) => hsFilter === "All" || h.kind === hsFilter);
      return <HotspotsList area={area} list={list} total={hs.length} filter={hsFilter} setFilter={setHsFilter} theme={theme} onPick={(k) => { setHsKey(k); const h = hs.find((x) => x.key === k); if (h) map.current?.flyTo(h.lon, h.lat, 1.2); }} />;
    }
    if (page === "areas")
      return <AreaCard name={poly && JSON.stringify(poly) === JSON.stringify(am.poly) ? `Area 1 · ${am.polyName}` : "Area 1"} sub={`${poly?.length ?? 0} vertices · ${am.name}`} res={areaRes} relVs={relVsIn} theme={theme}
        nowT={cumMode ? epochT : null} csv={areaCsv} onRedraw={startDraw} onReset={() => { setPoly(am.poly); }} />;
    if (detail && sel !== null)
      return <PixelCard d={detail} tab={tab} setTab={setTab} hotspotOf={hotspotOfPixel ? `${hotspotOfPixel.id} ${hotspotOfPixel.name}` : null} period={period} modelLabel={modelLabel}
        band={meta.band.mm_per_horizon[area]} backtestLabel={meta.backtest_label} isB={area !== meta.model.trained_on} bNote={meta.model.note} onClose={() => setSel(null)} />;
    return <OverviewCard area={area} areaName={am.name} vs={relVsAll} nPx={px.id.length} hotspots={hs} theme={theme} onHotspot={(k) => { setPage("hotspots"); setHsKey(k); }} onAllHotspots={() => goPage("hotspots")} />;
  })();

  return (
    <div className="cr" data-theme={theme}>
      <div style={{ position: "absolute", left: 20, top: 14, display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{ position: "relative", width: 20, height: 20, borderRadius: 6, background: "var(--accent)", overflow: "hidden" }}>
          <div style={{ position: "absolute", left: 4, right: 4, top: 8, height: 2, borderRadius: 1, background: "var(--accent-ink)" }} />
          <div style={{ position: "absolute", left: 4, right: 9, top: 12, height: 2, borderRadius: 1, background: "var(--accent-ink)", opacity: 0.55 }} />
        </div>
        <span style={{ fontSize: 14, fontWeight: 600, letterSpacing: "-0.01em" }}>Cryon</span>
        <span style={{ color: "var(--text-3)" }}>ground deformation screening, Azerbaijan</span>
        {!navOpen && <button className="btn hv" onClick={() => setNavOpen(true)} aria-label="Show sidebar" title="Show sidebar" style={{ width: 28, height: 28, marginLeft: 2, borderRadius: 8, color: "var(--text-2)" }}><Icon n="left_panel_open" /></button>}
      </div>

      {meta.synthetic && banner && (
        <div role="status" className="anim-drop-c" style={{ position: "absolute", left: "50%", top: 12, transform: "translateX(-50%)", display: "flex", alignItems: "center", gap: 8, height: 30, padding: "0 6px 0 12px", borderRadius: 999, background: "var(--panel)", boxShadow: "var(--shadow)", fontSize: 12, whiteSpace: "nowrap", zIndex: 3 }}>
          <span style={{ width: 7, height: 7, borderRadius: "50%", background: "#f59e0b" }} />
          <span><strong style={{ fontWeight: 600 }}>SYNTHETIC DATA:</strong> generated for pipeline testing, not real ground motion.</span>
          <button className="btn hv" onClick={() => setBanner(false)} aria-label="Hide synthetic data notice" style={{ width: 22, height: 22, borderRadius: "50%", color: "var(--text-3)" }}><Icon n="close" s={16} /></button>
        </div>
      )}

      <div style={{ position: "absolute", right: 20, top: 10, display: "flex", alignItems: "center", gap: 2 }}>
        {meta.synthetic && !banner && <button className="btn hv" onClick={() => setBanner(true)} title="Show synthetic data notice" style={{ gap: 6, height: 28, padding: "0 10px", borderRadius: 8, color: "var(--fc-text)", fontSize: 12, fontWeight: 500 }}><span style={{ width: 6, height: 6, borderRadius: "50%", background: "#f59e0b" }} />Synthetic</button>}
        <button className="btn hv" onClick={focusSearch} aria-label="Search" style={iconBtn}><Icon n="search" s={19} /></button>
        {themeBtn}
        <a className="btn hv" href={api.csvUrl(area)} download aria-label="Download ranking CSV" title="Download CSV (top 100)" style={{ ...iconBtn, textDecoration: "none" }}><Icon n="download" s={19} /></a>
      </div>

      {navOpen && (
        <div className="anim-side" style={{ position: "absolute", left: 12, top: 46, bottom: 24, width: 216, display: "flex", flexDirection: "column", gap: 12 }}>
          <nav aria-label="Main" style={{ flex: "none", display: "flex", flexDirection: "column", gap: 14, padding: 10, borderRadius: 14, background: "var(--panel)", boxShadow: "var(--shadow)" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
              <button className="btn" onClick={focusSearch} style={{ flex: 1, minWidth: 0, justifyContent: "flex-start", gap: 8, height: 30, padding: "0 8px", borderRadius: 8, background: "var(--panel-2)", color: "var(--text-3)", textAlign: "left" }}><Icon n="search" s={17} /><span style={{ flex: 1 }}>Search</span><span style={{ fontSize: 11 }}>⌘K</span></button>
              <button className="btn hv" onClick={() => setNavOpen(false)} aria-label="Hide sidebar" title="Hide sidebar" style={{ width: 30, height: 30, flex: "none", borderRadius: 8, color: "var(--text-2)" }}><Icon n="left_panel_close" /></button>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
              {navItems.map(([k, icon, label, badge]) => {
                const on = page === k;
                return (
                  <button key={k} className="btn hv fc" aria-current={on ? "page" : undefined} onClick={() => goPage(k)} style={{ justifyContent: "flex-start", gap: 9, height: 30, padding: "0 8px", borderRadius: 8, background: on ? "var(--active)" : "transparent", color: on ? "var(--text)" : "var(--text-2)", fontWeight: on ? 500 : 400, textAlign: "left" }}>
                    <Icon n={icon} style={{ color: on ? "var(--sel)" : "var(--text-3)" }} /><span style={{ flex: 1 }}>{label}</span><span style={{ fontSize: 11, color: "var(--text-3)" }}>{badge}</span>
                  </button>
                );
              })}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
              <span style={{ padding: "0 8px 4px", fontSize: 11, color: "var(--text-3)" }}>Study areas</span>
              {Object.keys(meta.areas).map((k) => {
                const on = area === k;
                return (
                  <button key={k} className="btn hv fc" onClick={() => setArea(k)} style={{ justifyContent: "flex-start", gap: 9, height: 30, padding: "0 8px", borderRadius: 8, background: on ? "var(--active)" : "transparent", color: on ? "var(--text)" : "var(--text-2)", textAlign: "left" }}>
                    <span style={{ width: 16, height: 16, display: "flex", alignItems: "center", justifyContent: "center", borderRadius: 4, background: on ? "var(--sel)" : "var(--active)", color: on ? "#fff" : "var(--text-2)", fontSize: 10, fontWeight: 600 }}>{k}</span>
                    <span style={{ flex: 1 }}>Area {k}</span><span style={{ fontSize: 11, color: "var(--text-3)" }}>{k === "A" ? "Ganja – Mingachevir" : meta.places[k].name}</span>
                  </button>
                );
              })}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
              <span style={{ padding: "0 8px 4px", fontSize: 11, color: "var(--text-3)" }}>Filters</span>
              <button role="switch" aria-checked={reliableOnly} className="btn hv" onClick={() => setReliableOnly(!reliableOnly)} style={{ justifyContent: "flex-start", gap: 9, height: 30, padding: "0 8px", borderRadius: 8, textAlign: "left" }}>
                <span style={{ flex: 1 }}>Reliable pixels only</span>
                <span style={{ position: "relative", width: 26, height: 15, borderRadius: 8, background: reliableOnly ? "var(--sel)" : "var(--border-2)", transition: "background-color .16s" }}><span style={{ position: "absolute", top: 2, left: reliableOnly ? 13 : 2, width: 11, height: 11, borderRadius: "50%", background: "#fff", transition: "left .12s" }} /></span>
              </button>
            </div>
            <div style={{ height: 1, background: "var(--border)" }} />
            <div style={{ display: "flex", flexDirection: "column", gap: 2, padding: "0 8px 2px", fontSize: 11, color: "var(--text-3)" }}>
              <span>Model · {modelLabel}</span><span>Validation MAE {meta.model.val_mae_mm.toFixed(2)} mm · {meta.step_days}-day steps</span>
            </div>
          </nav>
          <RankingCard area={area} rows={rank} sel={sel} theme={theme} csv={api.csvUrl(area)} onPick={(id) => { select(id); flyToPixel(id); }} />
        </div>
      )}

      <div className="map-tile" style={{ left: mapLeft, userSelect: "none", touchAction: "none" }}>
        <MapView ref={map} theme={theme} bbox={meta.areas[area].bbox} pixels={px} values={values} spacingDeg={spacing} reliableOnly={reliableOnly} selId={sel} hoverId={hover?.id ?? null}
          fitKey={fitKey} fitBox={fitBox} rings={rings} onRing={(k) => setHsKey(k)} poly={page === "areas" || drawPts ? poly : null}
          polyLabel={areaRes ? `${areaRes.km2.toFixed(1)} km²` : ""} drawPts={drawPts} onDrawClick={onDrawClick} onSelect={select} onHover={setHover} />

        {!drawPts && (
          <div style={{ position: "absolute", left: 16, top: 16, display: "flex", alignItems: "center", gap: 8, zIndex: 2 }}>
            <div style={{ display: "flex", alignItems: "center", height: 36, padding: "0 4px", borderRadius: 999, ...glass }}>
              {kpis.map((k, i) => (
                <div key={k.l} style={{ display: "flex", alignItems: "baseline", gap: 5, padding: "0 10px", borderLeft: i ? "1px solid var(--border)" : "0" }}>
                  <span style={{ fontWeight: 600, color: k.c }}>{k.v}</span><span style={{ fontSize: 11, color: "var(--text-3)" }}>{k.l}</span>
                </div>
              ))}
            </div>
            <div role="radiogroup" aria-label="Map layer" className="seg" style={{ height: 36, alignItems: "center", padding: 3, borderRadius: 999, ...glass }}>
              <span className="seg-pill" aria-hidden style={{ width: 96, background: "var(--accent)", transform: `translateX(${cumMode ? 96 : 0}px)` }} />
              {(["velocity", "cumulative"] as const).map((k) => (
                <button key={k} role="radio" aria-checked={mode === k} className="btn" onClick={() => { if (k === "velocity") setPlaying(false); setMode(k); }}
                  style={{ width: 96, height: 30, borderRadius: 999, fontWeight: 500, color: mode === k ? "var(--accent-ink)" : "var(--text-2)" }}>{k === "velocity" ? "Velocity" : "Cumulative"}</button>
              ))}
            </div>
          </div>
        )}
        {drawPts && (
          <div className="anim-drop-c" style={{ position: "absolute", left: "50%", top: 16, transform: "translateX(-50%)", display: "flex", alignItems: "center", gap: 12, height: 38, padding: "0 6px 0 14px", borderRadius: 999, background: "var(--accent)", color: "var(--accent-ink)", boxShadow: "var(--shadow)", whiteSpace: "nowrap", zIndex: 2 }}>
            <span>Click to add points · click the first point to close</span>
            <button className="btn" onClick={() => setDrawPts(null)} style={{ height: 28, padding: "0 12px", borderRadius: 999, background: "rgba(127,127,127,0.3)", color: "var(--accent-ink)" }}>Cancel</button>
          </div>
        )}

        <div style={{ position: "absolute", right: 16, top: 16, display: "flex", flexDirection: "column", gap: 2, padding: 3, borderRadius: 14, zIndex: 2, ...glass }}>
          {[["add", "Zoom in", () => map.current?.zoomBy(1)], ["remove", "Zoom out", () => map.current?.zoomBy(-1)], ["fit_screen", "Fit study area", () => map.current?.fit()], ["polyline", "Draw an area", startDraw]].map(([ic, label, fn]) => (
            <button key={ic as string} className="btn hv" aria-label={label as string} title={label as string} onClick={fn as () => void} style={{ width: 30, height: 30, borderRadius: 10, background: ic === "polyline" && drawPts ? "var(--accent)" : undefined, color: ic === "polyline" && drawPts ? "var(--accent-ink)" : undefined }}><Icon n={ic as string} /></button>
          ))}
        </div>

        <div style={{ position: "absolute", left: 16, bottom: 16, display: "flex", flexDirection: "column", gap: 4, width: 200, padding: "10px 12px", borderRadius: 14, fontSize: 10, color: "var(--text-3)", zIndex: 2, ...glass }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}><span style={{ color: "var(--text)", fontWeight: 500 }}>{cumMode ? "Cumulative, mm LOS" : "LOS velocity, mm/yr"}</span><span>away · toward</span></div>
          <div style={{ height: 6, borderRadius: 3, background: GRAD[theme] }} />
          <div style={{ display: "flex", justifyContent: "space-between" }}><span>{cumMode ? `−${30 * CUM_DIV}` : "−30"}</span><span>0</span><span>{cumMode ? `+${30 * CUM_DIV}` : "+30"}</span></div>
        </div>
        {!px && <div role="status" className="anim-fade" style={{ position: "absolute", left: "50%", top: "45%", transform: "translate(-50%,-50%)", padding: "12px 18px", borderRadius: 999, background: "var(--panel)", boxShadow: "var(--shadow)", color: "var(--text-2)", zIndex: 2 }}>Loading pixels for Area {area}…</div>}
        <span style={{ position: "absolute", right: 20, bottom: 12, fontSize: 10, color: "var(--text-3)", zIndex: 2 }}>Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors</span>

        {hover && !drawPts && tipPx !== undefined && px && (
          <div className="anim-fade" style={{ position: "absolute", left: hover.x + 14, top: Math.max(8, hover.y - 70), pointerEvents: "none", display: "flex", flexDirection: "column", gap: 2, padding: "8px 10px", borderRadius: 10, background: "var(--panel)", boxShadow: "var(--shadow)", fontSize: 12, whiteSpace: "nowrap", zIndex: 4 }}>
            <span style={{ fontWeight: 600 }}>Pixel {area}/{hover.id}</span>
            <span style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--text-2)" }}><span style={{ width: 8, height: 8, borderRadius: "50%", background: vColor(px.v[tipPx], theme) }} />{fmtV(px.v[tipPx])} mm/yr{cumMode && cum ? ` · ${fmtV(cum.data[tipPx * cum.cols + Math.min(epIdx, cum.cols - 1)] / 10)} mm by ${iso(epochT)}` : ""}</span>
            <span style={{ color: "var(--text-3)", display: "flex", alignItems: "center", gap: 6 }}><Q3 q={px.quality[tipPx]} h={9} />{px.quality[tipPx]} quality{px.reliable[tipPx] ? " · reliable" : ""}</span>
          </div>
        )}
      </div>

      <div style={{ position: "absolute", left: mapLeft + 8, right: 400, bottom: 10, display: "flex", flexDirection: "column", gap: 2, fontSize: 11, lineHeight: 1.45, color: "var(--text-3)", textAlign: "center", textWrap: "balance" }}>
        <span><strong style={{ fontWeight: 600, color: "var(--text-2)" }}>Disclaimer.</strong> {meta.disclaimer}</span>
        <span>{meta.los_note} · Data period {period} · {meta.attribution}</span>
      </div>

      <div className="card" style={{ position: "absolute", right: 24, top: 56, width: 344, display: "flex", flexDirection: "column", gap: 12, padding: "14px 16px 12px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <button className="btn fc" onClick={play} aria-label={playing ? "Pause" : "Play"} style={{ width: 40, height: 40, flex: "none", borderRadius: "50%", background: "var(--accent)", color: "var(--accent-ink)" }}><Icon n={playing ? "pause" : "play_arrow"} s={22} style={{ fontVariationSettings: "'FILL' 1" }} /></button>
          <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", lineHeight: 1.25 }}>
            <span style={{ fontSize: 17, fontWeight: 600, letterSpacing: "-0.01em" }}>{cumMode ? iso(epochT) : ep.end}</span>
            <span style={{ fontSize: 12, color: "var(--text-3)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{cumMode ? "Cumulative displacement" : "Average velocity, full period"} · {epIdx + 1}/{n}</span>
          </div>
          <button className="btn" onClick={() => setSpeed(speed === 1 ? 2 : speed === 2 ? 4 : 1)} style={{ height: 28, minWidth: 38, borderRadius: 999, background: "var(--hover)", fontSize: 12, fontWeight: 500 }}>{speed}×</button>
          <button className="btn" onClick={() => { setPlaying(false); setMode("velocity"); setEpoch(null); }} aria-label="Back to velocity" title="Back to velocity" style={{ width: 28, height: 28, borderRadius: "50%", background: "var(--hover)" }}><Icon n="restart_alt" s={16} /></button>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <div ref={track} onPointerDown={(e) => { setPlaying(false); dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); scrub(e); }} onPointerMove={(e) => dragging.current && scrub(e)} onPointerUp={() => (dragging.current = false)}
            style={{ position: "relative", height: 14, cursor: "pointer", touchAction: "none" }}>
            <div style={{ position: "absolute", left: 0, right: 0, top: 5, height: 4, borderRadius: 2, background: "var(--active)" }} />
            <div className={playing ? "tl-smooth" : undefined} style={{ position: "absolute", left: 0, width: `${(epIdx / Math.max(1, n - 1)) * 100}%`, top: 5, height: 4, borderRadius: 2, background: "var(--text)" }} />
            <div className={playing ? "tl-smooth" : undefined} style={{ position: "absolute", left: `${(epIdx / Math.max(1, n - 1)) * 100}%`, top: 0, width: 14, height: 14, transform: "translateX(-50%)", borderRadius: "50%", background: "var(--panel)", border: "2px solid var(--text)" }} />
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--text-3)" }}><span>{ep.start}</span><span>{ep.end}</span></div>
        </div>
      </div>

      <div style={{ position: "absolute", right: 24, top: 188, bottom: 92, width: 344, display: "flex", flexDirection: "column", pointerEvents: "none" }}>
        <div key={cardKey} className="anim-card" style={{ display: "flex", flexDirection: "column", minHeight: 0, maxHeight: "100%" }}>{rightCard}</div>
      </div>

      {palette && (
        <div className="anim-pop" style={{ position: "absolute", right: 24, bottom: 80, width: 344, maxHeight: 440, overflow: "auto", display: "flex", flexDirection: "column", padding: 6, borderRadius: 18, background: "var(--panel)", boxShadow: "var(--lift)", zIndex: 5 }}>
          {(() => {
            let gi = 0;
            return palItems.map((g) => (
              <div key={g.title}>
                <span style={{ display: "block", padding: "8px 10px 4px", fontSize: 11, color: "var(--text-3)" }}>{g.title}</span>
                {g.items.map((it) => {
                  const i = gi++;
                  return (
                    <button key={it.label} className="btn" onMouseDown={(e) => { e.preventDefault(); it.run(); }} onMouseEnter={() => setPi(i)} style={{ width: "100%", justifyContent: "flex-start", gap: 10, minHeight: 36, padding: "0 10px", borderRadius: 10, background: i === pi ? "var(--hover)" : "transparent", textAlign: "left" }}>
                      <Icon n={it.icon} s={17} style={{ color: i === pi ? "var(--sel)" : "var(--text-3)" }} /><span style={{ fontWeight: 500, whiteSpace: "nowrap" }}>{it.label}</span><span style={{ marginLeft: "auto", fontSize: 11, color: "var(--text-3)", whiteSpace: "nowrap" }}>{it.right}</span>
                    </button>
                  );
                })}
              </div>
            ));
          })()}
          {!flat.length && <div style={{ padding: 20, textAlign: "center", color: "var(--text-3)" }}>No matches. Try a place, a pixel number or “40.7, 47.0”.</div>}
        </div>
      )}
      <div style={{ position: "absolute", right: 24, bottom: 24, width: 344, height: 48, display: "flex", alignItems: "center", gap: 8, padding: "0 6px 0 16px", borderRadius: 999, background: "var(--panel)", boxShadow: "var(--shadow)", zIndex: 5 }}>
        <input ref={inputRef} value={q} onChange={(e) => { setQ(e.target.value); setPalette(true); setPi(0); }} onKeyDown={onQKey} onFocus={() => setPalette(true)} onBlur={() => setTimeout(() => setPalette(false), 120)}
          placeholder="Search a place, pixel, hotspot or coordinates" aria-label="Search" style={{ flex: 1, minWidth: 0, height: "100%", border: 0, outline: "none", background: "transparent", fontSize: 13 }} />
        <span style={{ padding: "0 6px", fontSize: 11, color: "var(--text-3)" }}>⌘K</span>
        <button className="btn" onMouseDown={(e) => { e.preventDefault(); flat[pi]?.run(); }} aria-label="Go" style={{ width: 36, height: 36, flex: "none", borderRadius: "50%", background: "var(--accent)", color: "var(--accent-ink)" }}><Icon n="arrow_upward" s={19} /></button>
      </div>
    </div>
  );
}
