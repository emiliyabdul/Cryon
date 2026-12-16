import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { api } from "./api";
import { AreaCard, HotspotCard, HotspotsList, Icon, OverviewCard, Q3, RankingCard } from "./Cards";
import { MapView, type HotRing, type MapHandle } from "./MapView";
import { Brand } from "./components/Brand";
import { PixelPanel } from "./components/PixelPanel";
import { TimeBar, type TimeSel } from "./components/TimeBar";
import { CUM_DIV, DAY, fmtV, GRAD, iso, toT, vColor, type Theme } from "./lib/colors";
import { gridSpacingDeg, reducedMotion } from "./lib/util";
import { How } from "./views/How";
import { Intro } from "./views/Intro";
import type { AreaResult, ForecastMap, Hotspot, Meta, PixelDetail, Pixels, RankRow } from "./types";

type View = "intro" | "how" | "map";
type Page = "overview" | "pixel" | "hotspots" | "areas";
type Layer = "velocity" | "displacement" | "forecast";
interface Cum { data: Int16Array; rows: number; cols: number }
interface PalItem { icon: string; label: string; right: string; run: () => void }

/** #map, #map/A or #map/A/7607 (a shareable pixel link), #how, or nothing for the intro. */
const parseHash = (): { view: View; area?: string; pixel?: number } => {
  const h = location.hash.replace(/^#/, "");
  if (h === "how") return { view: "how" };
  if (!h.startsWith("map")) return { view: "intro" };
  const [, a, p] = h.split("/");
  return { view: "map", area: a || undefined, pixel: p && /^\d+$/.test(p) ? Number(p) : undefined };
};
/** Runs a state change as one view transition (shared stage and brand morph), instantly where unsupported or under reduced motion. */
const transition = (fn: () => void) => {
  const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
  if (!doc.startViewTransition || reducedMotion()) return fn();
  doc.startViewTransition(() => flushSync(fn));
};
/** Smallest "nice" bound covering 95 % of the magnitudes, used as the colour range of a forecast layer. */
const niceRange = (vs: number[]) => {
  if (!vs.length) return 10;
  const a = vs.map(Math.abs).sort((x, y) => x - y), p = a[Math.floor(a.length * 0.95)] ?? 10;
  return [2, 3, 5, 8, 10, 15, 20, 30, 50].find((s) => s >= p) ?? 50;
};

/** True while the media query matches (phone layout). */
function useMedia(query: string): boolean {
  const [on, setOn] = useState(() => typeof matchMedia !== "undefined" && matchMedia(query).matches);
  useEffect(() => {
    const m = matchMedia(query), f = () => setOn(m.matches);
    f(); m.addEventListener("change", f);
    return () => m.removeEventListener("change", f);
  }, [query]);
  return on;
}

export default function App() {
  const init = useMemo(parseHash, []);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("cryon-theme") === "dark" ? "dark" : "light"));
  const [view, setView] = useState<View>(init.view);
  const [page, setPage] = useState<Page>(init.pixel ? "pixel" : "overview");
  const [area, setAreaState] = useState(init.area === "B" ? "B" : "A");
  const [sel, setSel] = useState<number | null>(init.pixel ?? null);
  const [layer, setLayer] = useState<Layer>("velocity");
  const [pos, setPos] = useState<number | null>(null);
  const [hIdx, setHIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [reliableOnly, setReliableOnly] = useState(false);
  const [hsKey, setHsKey] = useState<number | null>(null);
  const [hsFilter, setHsFilter] = useState("All");
  const [poly, setPoly] = useState<[number, number][] | null>(null);
  const [drawPts, setDrawPts] = useState<[number, number][] | null>(null);
  const [areaRes, setAreaRes] = useState<AreaResult | null>(null);
  const [q, setQ] = useState("");
  const [palette, setPalette] = useState(false);
  const [dataMenu, setDataMenu] = useState(false);
  const [pi, setPi] = useState(0);
  const [hover, setHover] = useState<{ id: number; x: number; y: number } | null>(null);
  const mobile = useMedia("(max-width: 760px)");
  const [sheet, setSheet] = useState(init.pixel !== undefined && init.pixel !== null);
  const [pixelsBy, setPixelsBy] = useState<Record<string, Pixels>>({});
  const [cumBy, setCumBy] = useState<Record<string, Cum>>({});
  const [fcBy, setFcBy] = useState<Record<string, ForecastMap>>({});
  const [hsBy, setHsBy] = useState<Record<string, Hotspot[]>>({});
  const [rankBy, setRankBy] = useState<Record<string, RankRow[]>>({});
  const [detail, setDetail] = useState<PixelDetail | null>(null);
  const [howDetail, setHowDetail] = useState<PixelDetail | null>(null);
  const map = useRef<MapHandle>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const fail = (e: unknown) => setError(String(e));

  const switchTheme = () => transition(() => setTheme((t) => { const n = t === "dark" ? "light" : "dark"; localStorage.setItem("cryon-theme", n); return n; }));
  const go = useCallback((v: View) => {
    transition(() => setView(v));
    history.replaceState(null, "", v === "intro" ? location.pathname : `#${v}`);
  }, []);
  useEffect(() => { const h = () => setView(parseHash().view); addEventListener("hashchange", h); return () => removeEventListener("hashchange", h); }, []);
  // keep the address bar on the open pixel, so the link can be shared
  useEffect(() => {
    if (view !== "map") return;
    history.replaceState(null, "", `#map/${area}${sel !== null && page === "pixel" ? `/${sel}` : ""}`);
  }, [view, area, sel, page]);

  useEffect(() => { api.meta().then(setMeta).catch(fail); }, []);
  useEffect(() => {
    if (!meta || pixelsBy[area]) return;
    api.pixels(area).then((p) => setPixelsBy((s) => ({ ...s, [area]: p }))).catch(fail);
    api.cumulative(area).then((c) => setCumBy((s) => ({ ...s, [area]: c }))).catch(fail);
    api.forecastMap(area).then((f) => setFcBy((s) => ({ ...s, [area]: f }))).catch(() => {});
    api.hotspots(area).then((h) => setHsBy((s) => ({ ...s, [area]: h }))).catch(fail);
    api.ranking(area).then((r) => setRankBy((s) => ({ ...s, [area]: r }))).catch(fail);
  }, [meta, area, pixelsBy]);
  useEffect(() => {
    if (sel === null) { setDetail(null); return; }
    let live = true;
    api.pixel(area, sel).then((d) => live && setDetail(d)).catch(() => { if (live) { setSel(null); setPage("overview"); } });
    return () => { live = false; };
  }, [sel, area]);
  const topA = rankBy.A?.[0] ?? null;
  useEffect(() => { if (topA && !howDetail) api.pixel("A", topA.pixel_id).then(setHowDetail).catch(() => {}); }, [topA, howDetail]);

  const px = pixelsBy[area] ?? null, cum = cumBy[area] ?? null, fcm = fcBy[area] ?? null, hs = hsBy[area] ?? [], rank = rankBy[area] ?? [];
  const am = meta?.places[area];
  const ep = meta?.epochs[area];
  const n = ep?.n ?? 1;
  const epIdx = pos === null ? n - 1 : Math.max(0, Math.min(n - 1, Math.round(pos)));
  const epochT = ep ? toT(ep.start) + epIdx * (meta?.step_days ?? 12) * DAY : 0;
  const dates = useMemo(() => (ep ? Array.from({ length: n }, (_, i) => iso(toT(ep.start) + i * (meta?.step_days ?? 12) * DAY)) : []), [ep, n, meta]);
  const idIndex = useMemo(() => new Map((px?.id ?? []).map((id, i) => [id, i])), [px]);
  const hz = fcm?.horizons ?? meta?.horizons ?? [];
  const hI = Math.min(hIdx, Math.max(0, hz.length - 1));
  const fcRange = useMemo(() => (fcm && px ? niceRange(fcm.model[hI].filter((v, i): v is number => v !== null && !!px.reliable[i])) : 10), [fcm, px, hI]);

  /* ---- colour values of the active layer, scaled to the ±30 colour range ---- */
  const values = useMemo(() => {
    if (!px) return null;
    const out = new Float32Array(px.id.length);
    if (layer === "forecast" && fcm) {
      const k = 30 / fcRange, row = fcm.model[hI];
      for (let i = 0; i < out.length; i++) out[i] = row[i] === null ? NaN : (row[i] as number) * k;
      return out;
    }
    if (layer === "displacement" && cum) {
      for (let i = 0; i < out.length; i++) { const raw = cum.data[i * cum.cols + Math.min(epIdx, cum.cols - 1)]; out[i] = raw === -32768 ? NaN : raw / 10 / CUM_DIV; }
      return out;
    }
    for (let i = 0; i < out.length; i++) out[i] = px.v[i];
    return out;
  }, [px, cum, fcm, layer, epIdx, hI, fcRange]);
  const spacing = useMemo(() => (px ? gridSpacingDeg(px) : 0.003), [px]);
  const areaMean = useMemo(() => {
    if (!cum || !px) return null;
    const s = new Float64Array(cum.cols), c = new Uint32Array(cum.cols);
    for (let i = 0; i < cum.rows; i++) {
      if (!px.reliable[i]) continue;
      for (let j = 0; j < cum.cols; j++) { const r = cum.data[i * cum.cols + j]; if (r !== -32768) { s[j] += r / 10; c[j]++; } }
    }
    return Array.from(s, (v, j) => (c[j] ? v / c[j] : 0));
  }, [cum, px]);
  const stops = useMemo(() => hz.map((h, j) => {
    let mean: number | null = null;
    if (fcm && px) { let s = 0, c = 0; fcm.model[j].forEach((v, i) => { if (v !== null && px.reliable[i]) { s += v; c++; } }); mean = c ? s / c : null; }
    return { label: `+${h * (meta?.step_days ?? 12)}d`, date: fcm?.dates[j] ?? "", mean };
  }), [hz, fcm, px, meta]);
  const timeSel: TimeSel = layer === "displacement" ? { kind: "past", pos: pos ?? n - 1 } : layer === "forecast" ? { kind: "future", h: hI } : { kind: "none" };

  /* ---- playback through the observed passes ---- */
  const speedRef = useRef(speed); speedRef.current = speed;
  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now();
    const step = (now: number) => {
      const dt = (now - last) / 1000; last = now;
      let done = false;
      setPos((p) => { const next = Math.min(n - 1, (p ?? 0) + dt * 8 * speedRef.current); if (next >= n - 1) done = true; return next; });
      if (done) setPlaying(false); else raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing, n]);
  const play = () => {
    if (playing) return setPlaying(false);
    setLayer("displacement");
    setPos((p) => (p === null || p >= n - 1 ? 0 : p));
    setPlaying(true);
  };

  /* ---- navigation / selection ---- */
  const setArea = (a: string) => {
    if (a === area) return;
    setPlaying(false); setSel(null); setHsKey(null); setPos(null); setPalette(false); setAreaRes(null); setAreaState(a);
    setPage((p) => (p === "pixel" ? "overview" : p));
    setPoly(meta?.places[a].poly ?? null);
  };
  const goPage = (p: Page) => { setPage(p); setPalette(false); setDrawPts(null); if (p !== "hotspots") setHsKey(null); };
  const select = (id: number) => { setPage("pixel"); setHsKey(null); setSel(id); setPalette(false); setSheet(true); };
  const flyToPixel = (id: number) => { const i = idIndex.get(id); if (i !== undefined && px) map.current?.flyTo(px.lon[i], px.lat[i], 1.2); };
  const flown = useRef(false);
  useEffect(() => { if (!flown.current && init.pixel && px && idIndex.has(init.pixel)) { flown.current = true; setTimeout(() => flyToPixel(init.pixel!), 700); } });

  /* ---- area polygon ---- */
  useEffect(() => { if (meta && !poly) setPoly(meta.places[area].poly); }, [meta, area, poly]);
  useEffect(() => {
    if (!poly || page !== "areas") return;
    let live = true;
    setAreaRes(null);
    api.area(area, poly).then((r) => live && setAreaRes(r)).catch(fail);
    return () => { live = false; };
  }, [poly, area, page]);
  const startDraw = () => { setPlaying(false); setDrawPts([]); setPalette(false); setPage("areas"); };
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
  /** Every pixel with its velocity and the forecast change at each horizon. */
  const forecastCsv = useMemo(() => {
    if (!px || !fcm || !meta) return "";
    const L = [`# Cryon forecast for Area ${area} from ${fcm.origin_date}: change in mm from each pixel's last value, along the satellite line of sight.`, `# ${meta.disclaimer}`, `# ${meta.attribution}`,
      ["pixel_id", "lon", "lat", "velocity_mm_yr", "quality", "reliable", ...hz.flatMap((h) => [`model_${h * 12}d`, `lo_${h * 12}d`, `hi_${h * 12}d`])].join(",")];
    for (let i = 0; i < px.id.length; i++)
      L.push([px.id[i], px.lon[i], px.lat[i], px.v[i], px.quality[i], px.reliable[i], ...hz.flatMap((_, j) => [fcm.model[j][i] ?? "", fcm.lo[j][i] ?? "", fcm.hi[j][i] ?? ""])].join(","));
    return URL.createObjectURL(new Blob([L.join("\n")], { type: "text/csv" }));
  }, [px, fcm, meta, area, hz]);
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
  const fitKey = `${px ? 1 : 0}|${area}|${page === "areas" ? "areas:" + JSON.stringify(poly) : "map"}|${view}`;
  const tipPx = hover && px ? idIndex.get(hover.id) : undefined;

  /* ---- search palette ---- */
  const palItems = useMemo(() => {
    if (!meta || !px || !am) return [] as { title: string; items: PalItem[] }[];
    const groups: { title: string; items: PalItem[] }[] = [], qq = q.trim().toLowerCase();
    const m = qq.match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/);
    if (m) groups.push({ title: "Coordinates", items: [{ icon: "my_location", label: `${(+m[1]).toFixed(4)}° N, ${(+m[2]).toFixed(4)}° E`, right: "go to point", run: () => { setPalette(false); map.current?.flyTo(+m[2], +m[1], 2.2); } }] });
    const places = am.places.filter((p) => !qq || p.name.toLowerCase().includes(qq)).slice(0, qq ? 5 : 3).map((p) => ({ icon: p.kind === "water" ? "water" : "location_on", label: p.name, right: `${p.lat.toFixed(2)}° N ${p.lon.toFixed(2)}° E`, run: () => { setPalette(false); map.current?.flyTo(p.lon, p.lat, 1.8); } }));
    if (places.length) groups.push({ title: `Places in Area ${area}`, items: places });
    const hsi = hs.filter((h) => !qq || h.name.toLowerCase().includes(qq) || h.id.toLowerCase().includes(qq)).slice(0, qq ? 4 : 2).map((h) => ({ icon: "bubble_chart", label: `${h.id} · ${h.name}`, right: `${fmtV(h.stats.mean)} mm/yr`, run: () => { setPalette(false); setPage("hotspots"); setHsKey(h.key); } }));
    if (hsi.length) groups.push({ title: "Hotspots", items: hsi });
    const ids = qq && /^\d+$/.test(qq) ? px.id.filter((id) => String(id).startsWith(qq)) : qq ? [] : rank.map((r) => r.pixel_id);
    const pxs = ids.slice(0, 3).map((id) => { const i = idIndex.get(id)!; return { icon: "adjust", label: `Pixel ${area}/${id}`, right: `${fmtV(px.v[i])} mm/yr`, run: () => { select(id); flyToPixel(id); } }; });
    if (pxs.length) groups.push({ title: qq ? "Pixels" : "Fastest reliable pixels", items: pxs });
    const other = area === "A" ? "B" : "A";
    const acts: PalItem[] = [
      { icon: "polyline", label: "Draw an area", right: "measure statistics", run: startDraw },
      { icon: "play_circle", label: "Play six years of motion", right: "", run: () => { setPalette(false); play(); } },
      { icon: "online_prediction", label: "Show the 180-day forecast", right: "", run: () => { setPalette(false); setLayer("forecast"); setHIdx(hz.length - 1); } },
      { icon: "swap_horiz", label: "Switch to Area " + other, right: meta.places[other].name, run: () => setArea(other) },
      { icon: "school", label: "How it works", right: "", run: () => { setPalette(false); go("how"); } },
    ].filter((x) => !qq || x.label.toLowerCase().includes(qq));
    if (acts.length) groups.push({ title: "Actions", items: acts });
    return groups;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta, px, am, hs, rank, q, area, theme, idIndex, hz]);
  const flat = palItems.flatMap((g) => g.items);
  const focusSearch = useCallback(() => { inputRef.current?.focus(); setPalette(true); setPi(0); }, []);
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); if (view !== "map") go("map"); setTimeout(focusSearch, 50); }
      else if (e.key === "Escape") { setPalette(false); setDataMenu(false); setDrawPts(null); inputRef.current?.blur(); }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [focusSearch, view, go]);
  const onQKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setPi((i) => Math.min(flat.length - 1, i + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setPi((i) => Math.max(0, i - 1)); }
    else if (e.key === "Enter") flat[pi]?.run();
  };

  if (error) return (
    <div className="cr" data-theme={theme} style={{ display: "grid", placeItems: "center" }}>
      <div role="alert" style={{ maxWidth: 440, textAlign: "center" }}><Brand size={30} /><p style={{ color: "var(--ink-2)" }}>The demo data could not be loaded ({error}). The server may still be waking up: reload in a few seconds.</p></div>
    </div>
  );
  if (!meta || !am || !ep) return (
    <div className="cr" data-theme={theme} style={{ display: "grid", placeItems: "center" }}>
      <div style={{ display: "grid", justifyItems: "center", gap: 10, color: "var(--ink-3)" }}><Brand size={34} /><span>Waking the server and loading radar data…</span></div>
    </div>
  );
  if (view === "intro") return (
    <div className="cr" data-theme={theme}>
      <Intro theme={theme} px={pixelsBy.A ?? null} top={topA} passes={meta.epochs.A.n} areaName="Ganja, Mingachevir and the Kura lowland"
        onOpen={() => go("map")} onHow={() => go("how")} onTheme={switchTheme} />
    </div>
  );
  if (view === "how") return (
    <div className="cr" data-theme={theme}>
      <How theme={theme} meta={meta} d={howDetail} onOpen={() => go("map")} onBack={() => go("intro")} onTheme={switchTheme} />
    </div>
  );

  const modelLabel = `${meta.model.type.toUpperCase()}, trained on Area ${meta.model.trained_on}`;
  const baselineName = (() => { const b = meta.baseline[area]; const names: Record<string, string> = { ridge: "Ridge regression", persistence: "Persistence", linear_trend: "Linear trend", mean_last_k: "Mean of the last k passes", trend_seasonal: "Trend + seasonal" }; return b ? names[b.family] ?? b.family : "best simple baseline"; })();
  const hotspotOfPixel = sel !== null ? hs.find((h) => h.members.some((m) => m.id === sel)) : undefined;
  const cardKey = `${area}|${page}|${page === "hotspots" ? hsKey ?? "list" : ""}|${page === "pixel" ? detail?.pixel_id ?? "" : ""}`;
  const areaKeys = Object.keys(meta.areas);
  const tabs: [Page, string, string][] = [["overview", "Overview", ""], ["pixel", "Pixel", sel !== null ? `${area}/${sel}` : ""], ["hotspots", "Hotspots", String(hs.length)], ["areas", "Area", ""]];
  const legend = layer === "forecast"
    ? { title: `Forecast change in the next ${hz[hI] * 12} days, mm`, lo: `−${fcRange}`, hi: `+${fcRange}` }
    : layer === "displacement" ? { title: `Moved since ${ep.start}, mm`, lo: `−${30 * CUM_DIV}`, hi: `+${30 * CUM_DIV}` }
    : { title: "Average velocity 2017–2022, mm/yr", lo: "−30", hi: "+30" };
  const readout = layer === "forecast"
    ? { big: fcm?.dates[hI] ?? "", small: `forecast · ${hz[hI] * 12} days after the last pass` }
    : layer === "displacement" ? { big: iso(epochT), small: `pass ${epIdx + 1} of ${n}` } : { big: `${ep.start.slice(0, 4)}–${ep.end.slice(0, 4)}`, small: "average velocity" };
  const tipVal = (i: number) => {
    if (layer === "forecast" && fcm) { const v = fcm.model[hI][i]; return v === null ? "no forecast" : `${fmtV(v)} mm in ${hz[hI] * 12} days (forecast)`; }
    if (layer === "displacement" && cum) { const r = cum.data[i * cum.cols + Math.min(epIdx, cum.cols - 1)]; return r === -32768 ? "no data on this date" : `${fmtV(r / 10)} mm by ${iso(epochT)}`; }
    return `${fmtV(px!.v[i])} mm/yr`;
  };

  const side = (() => {
    if (!px) return <div className="card" style={{ padding: 20, color: "var(--ink-3)" }}>Loading pixels for Area {area}…</div>;
    if (page === "hotspots") {
      if (hsSel) return <HotspotCard h={hsSel} theme={theme} area={area} modelLabel={modelLabel} onBack={() => setHsKey(null)} onMember={select} />;
      const list = hs.filter((h) => hsFilter === "All" || h.kind === hsFilter);
      return <HotspotsList area={area} list={list} total={hs.length} filter={hsFilter} setFilter={setHsFilter} theme={theme} onPick={(k) => { setHsKey(k); const h = hs.find((x) => x.key === k); if (h) map.current?.flyTo(h.lon, h.lat, 1.2); }} />;
    }
    if (page === "areas")
      return <AreaCard name={poly && JSON.stringify(poly) === JSON.stringify(am.poly) ? `Example area · ${am.polyName}` : "Your area"} sub={`${poly?.length ?? 0} vertices · ${am.name}`} res={areaRes} relVs={relVsIn} theme={theme}
        nowT={layer === "displacement" ? epochT : null} csv={areaCsv} onRedraw={startDraw} onReset={() => setPoly(am.poly)} />;
    if (page === "pixel") {
      if (sel === null) return <div className="card empty-card"><Icon n="touch_app" s={28} /><b>Pick a pixel</b><span>Click any point on the map, or a row in the ranking, to see its six‑year history, the forecast at every horizon and how the model did before.</span></div>;
      if (!detail) return <div className="card" style={{ padding: 20, color: "var(--ink-3)" }}>Loading pixel {area}/{sel}…</div>;
      return <PixelPanel d={detail} places={am.places} hotspotOf={hotspotOfPixel ? `${hotspotOfPixel.id} ${hotspotOfPixel.name}` : null} modelLabel={modelLabel} baselineName={baselineName}
        band={meta.band.mm_per_horizon[area]} isB={area !== meta.model.trained_on} bNote={meta.model.note} disclaimer={meta.disclaimer} attribution={meta.attribution}
        onClose={() => { setSel(null); setPage("overview"); }} />;
    }
    return (
      <>
        <OverviewCard area={area} areaName={am.name} vs={relVsAll} nPx={px.id.length} hotspots={hs} theme={theme} onHotspot={(k) => { setPage("hotspots"); setHsKey(k); }} onAllHotspots={() => goPage("hotspots")} />
        <div style={{ height: 380, display: "flex" }}><RankingCard area={area} rows={rank} sel={sel} theme={theme} csv={api.csvUrl(area)} onPick={(id) => { select(id); flyToPixel(id); }} /></div>
      </>
    );
  })();
  const layerBtns: [Layer, string, string][] = [["velocity", "Velocity", "speed"], ["displacement", "Over time", "history"], ["forecast", "Forecast", "online_prediction"]];
  const layerIdx = layerBtns.findIndex((l) => l[0] === layer);
  const segW = mobile ? 118 : 170, layW = mobile ? 98 : 104;

  return (
    <div className="cr ex enter" data-theme={theme}>
      <header className="ex-top">
        <Brand size={24} onClick={() => go("intro")} label="Cryon, back to start" />
        <div role="radiogroup" aria-label="Study area" className="seg segbox area">
          <span className="seg-pill" aria-hidden style={{ left: 4 + areaKeys.indexOf(area) * segW, width: segW, background: "var(--away)" }} />
          {areaKeys.map((k) => (
            <button key={k} role="radio" aria-checked={area === k} className="btn" onClick={() => setArea(k)} style={{ width: segW }}>{k} · {k === "A" ? (mobile ? "Ganja" : "Ganja–Mingachevir") : meta.places[k].name}</button>
          ))}
        </div>
        <div className="search">
          <Icon n="search" s={18} />
          <input ref={inputRef} value={q} onChange={(e) => { setQ(e.target.value); setPalette(true); setPi(0); }} onKeyDown={onQKey} onFocus={() => setPalette(true)} onBlur={() => setTimeout(() => setPalette(false), 140)}
            placeholder="Search a place, pixel number or 40.7, 46.5" aria-label="Search" />
          <span className="kbd">⌘K</span>
          {palette && (
            <div className="palette anim-pop">
              {(() => {
                let gi = 0;
                return palItems.map((g) => (
                  <div key={g.title}>
                    <span className="pal-group">{g.title}</span>
                    {g.items.map((it) => {
                      const i = gi++;
                      return (
                        <button key={it.label} className={`btn pal-item${i === pi ? " on" : ""}`} onMouseDown={(e) => { e.preventDefault(); it.run(); }} onMouseEnter={() => setPi(i)}>
                          <Icon n={it.icon} s={18} /><span className="l">{it.label}</span><span className="r">{it.right}</span>
                        </button>
                      );
                    })}
                  </div>
                ));
              })()}
              {!flat.length && <div style={{ padding: 20, textAlign: "center", color: "var(--ink-3)" }}>No matches. Try a place, a pixel number or “40.7, 47.0”.</div>}
            </div>
          )}
        </div>
        <span className="spacer" />
        <button className="btn text-btn" onClick={() => go("how")} aria-label="How it works"><Icon n="school" s={18} /><span className="lbl">How it works</span></button>
        <div className="menu-wrap">
          <button className="btn text-btn" aria-expanded={dataMenu} onClick={() => setDataMenu(!dataMenu)} aria-label="Data"><Icon n="database" s={18} /><span className="lbl">Data</span><Icon n="expand_more" s={16} /></button>
          {dataMenu && (
            <div className="menu anim-pop" onMouseLeave={() => setDataMenu(false)}>
              <span className="pal-group">Download, Area {area}</span>
              <a className="btn pal-item" href={api.csvUrl(area)} download onClick={() => setDataMenu(false)}><Icon n="leaderboard" s={18} /><span className="l">Fastest 100 reliable pixels</span><span className="r">CSV</span></a>
              <a className={`btn pal-item${forecastCsv ? "" : " off"}`} href={forecastCsv || undefined} download={`cryon_forecast_${area}.csv`} onClick={() => setDataMenu(false)}><Icon n="online_prediction" s={18} /><span className="l">Every pixel, all 5 forecast horizons</span><span className="r">CSV</span></a>
              {detail && sel !== null && <span className="pal-note">The open pixel's full history is in its panel (download icon).</span>}
              <span className="pal-group">For developers</span>
              <a className="btn pal-item" href="/docs" target="_blank" rel="noreferrer"><Icon n="api" s={18} /><span className="l">API reference</span><span className="r">/docs</span></a>
              <a className="btn pal-item" href={`/api/forecast/${area}`} target="_blank" rel="noreferrer"><Icon n="data_object" s={18} /><span className="l">Forecast map JSON</span><span className="r">/api</span></a>
              <span className="pal-note">{meta.attribution}</span>
            </div>
          )}
        </div>
        <button className="btn icon-btn" onClick={switchTheme} aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"} title="Theme"><Icon n={theme === "dark" ? "light_mode" : "dark_mode"} s={20} /></button>
      </header>

      <section className="ex-map" style={{ userSelect: "none", touchAction: "none" }}>
        <MapView ref={map} theme={theme} bbox={meta.areas[area].bbox} pixels={px} values={values} spacingDeg={spacing} reliableOnly={reliableOnly} selId={sel} hoverId={hover?.id ?? null}
          fitKey={fitKey} fitBox={fitBox} rings={rings} onRing={(k) => setHsKey(k)} poly={page === "areas" || drawPts ? poly : null}
          polyLabel={areaRes ? `${areaRes.km2.toFixed(1)} km²` : ""} drawPts={drawPts} onDrawClick={onDrawClick} onSelect={(id) => select(id)} onHover={setHover} />
        {drawPts && (
          <div className="draw-hint"><span>Click to add points · click the first point to close</span>
            <button className="btn" onClick={() => setDrawPts(null)} style={{ height: 30, padding: "0 14px", borderRadius: 999, background: "rgba(127,127,127,0.3)", color: "inherit" }}>Cancel</button></div>
        )}
        <div className="map-tools">
          {([["add", "Zoom in", () => map.current?.zoomBy(1)], ["remove", "Zoom out", () => map.current?.zoomBy(-1)], ["fit_screen", "Fit study area", () => map.current?.fit()], ["polyline", "Draw an area", startDraw]] as const).map(([ic, label, fn]) => (
            <button key={ic} className={`btn${ic === "polyline" && drawPts ? " on" : ""}`} aria-label={label} title={label} onClick={fn}><Icon n={ic} s={19} /></button>
          ))}
        </div>
        <div className="layer-card">
          <div role="radiogroup" aria-label="Map shows" className="seg segbox layer-seg">
            <span className="seg-pill" aria-hidden style={{ left: 4 + layerIdx * layW, width: layW, background: "var(--primary)" }} />
            {layerBtns.map(([k, label, icon]) => (
              <button key={k} role="radio" aria-checked={layer === k} className="btn" style={{ width: layW }} disabled={k === "forecast" && !fcm}
                onClick={() => { setPlaying(false); setLayer(k); }}><Icon n={icon} s={16} />{label}</button>
            ))}
          </div>
          <div className="lg-title">{legend.title}</div>
          <div className="ramp" style={{ background: GRAD[theme] }} />
          <div className="lg-ends"><span>{legend.lo} away</span><span>0</span><span>toward {legend.hi}</span></div>
          <button role="switch" aria-checked={reliableOnly} className="btn lg-switch" onClick={() => setReliableOnly(!reliableOnly)}><span className="switch" />Reliable pixels only</button>
        </div>
        {!px && <div role="status" className="map-tip" style={{ left: "50%", top: "45%", transform: "translate(-50%,-50%)", padding: "12px 18px", fontSize: 13 }}>Loading pixels for Area {area}…</div>}
        <span className="attr">Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors</span>
        {hover && !drawPts && tipPx !== undefined && px && (
          <div className="map-tip anim-fade" style={{ left: hover.x + 14, top: Math.max(8, hover.y - 72) }}>
            <span style={{ fontWeight: 700 }}>Pixel {area}/{hover.id}</span>
            <span style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--ink-2)" }}><span style={{ width: 9, height: 9, borderRadius: "50%", background: vColor(px.v[tipPx], theme) }} />{tipVal(tipPx)}</span>
            <span style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--ink-3)" }}><Q3 q={px.quality[tipPx]} h={9} />{px.quality[tipPx]} quality{px.reliable[tipPx] ? " · reliable" : ""} · click for details</span>
          </div>
        )}
      </section>

      <aside className={`ex-side${sheet ? " open" : ""}`} aria-label="Details">
        <button className="btn sheet-handle" onClick={() => setSheet(!sheet)} aria-expanded={sheet} aria-label={sheet ? "Collapse details" : "Expand details"}><i /></button>
        <div role="tablist" className="side-tabs">
          {tabs.map(([k, label, badge]) => (
            <button key={k} role="tab" aria-selected={page === k} className="btn" onClick={() => { goPage(k); setSheet(true); }}>{label}{badge && <span className="badge">{badge}</span>}</button>
          ))}
        </div>
        <div key={cardKey} className="anim-card side-body">{side}</div>
      </aside>

      <section className="ex-time" aria-label="Time">
        <button className="btn play" onClick={play} aria-label={playing ? "Pause" : "Play six years of motion"}><Icon n={playing ? "pause" : "play_arrow"} s={24} style={{ fontVariationSettings: "'FILL' 1" }} /></button>
        <TimeBar dates={dates} mean={areaMean} horizons={stops} sel={timeSel}
          onPast={(p) => { setPlaying(false); setLayer("displacement"); setPos(p); }} onFuture={(j) => { setPlaying(false); setLayer("forecast"); setHIdx(j); }} />
        <div className="when"><b>{readout.big}</b><small>{readout.small}</small></div>
        <button className="btn speed" onClick={() => setSpeed(speed === 1 ? 2 : speed === 2 ? 4 : 1)} aria-label={`Playback speed ${speed}x`} title="Playback speed">{speed}×</button>
      </section>

      <footer className="ex-foot" title={`${meta.disclaimer} ${meta.los_note}`}><b>Screening only.</b><span>{meta.disclaimer} Values are along the satellite line of sight. {meta.attribution}</span></footer>
    </div>
  );
}
