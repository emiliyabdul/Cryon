import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import * as maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { colorExpr, QOP, type Theme } from "./lib/colors";
import { circlePolygon, PAD, reducedMotion } from "./lib/util";
import type { Pixels } from "./types";

maplibregl.setWorkerUrl(workerUrl);

const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/";
const tiles = (p: string) => [`${ESRI}${p}/MapServer/tile/{z}/{y}/{x}`];
const MAP_LAYERS: Record<Theme, { base: string; ref: string; hill: string }> = {
  light: { base: "Canvas/World_Light_Gray_Base", ref: "Canvas/World_Light_Gray_Reference", hill: "Elevation/World_Hillshade" },
  dark: { base: "Canvas/World_Dark_Gray_Base", ref: "Canvas/World_Dark_Gray_Reference", hill: "Elevation/World_Hillshade_Dark" },
};

export interface MapHandle {
  zoomBy(d: number): void;
  fit(): void;
  flyTo(lon: number, lat: number, dz?: number): void;
}
export interface HotRing { key: number; lon: number; lat: number; radKm: number; label: string; color: string; on: boolean }

interface Props {
  theme: Theme;
  bbox: [number, number, number, number];
  pixels: Pixels | null;
  values: Float32Array | null;       // colour value per pixel, already scaled to the +-30 colour range
  spacingDeg: number;
  reliableOnly: boolean;
  selId: number | null;
  hoverId: number | null;
  fitKey: string;                    // changing it refits the view
  fitBox: [number, number, number, number] | null;
  rings: HotRing[];
  onRing: (key: number) => void;
  poly: [number, number][] | null;   // finished polygon
  polyLabel: string;
  drawPts: [number, number][] | null; // drawing in progress (null = not drawing)
  onDrawClick: (lon: number, lat: number, closing: boolean) => void;
  onSelect: (id: number) => void;
  onHover: (h: { id: number; x: number; y: number } | null) => void;
}

const EMPTY: GeoJSON.FeatureCollection = { type: "FeatureCollection", features: [] };

function radiusStops(spacing: number): unknown[] {
  const e: unknown[] = ["interpolate", ["linear"], ["zoom"]];
  for (let z = 5; z <= 14; z++) {
    const r = ((spacing * 512 * Math.pow(2, z)) / 360) * 0.6;
    e.push(z, Math.max(2.4, Math.min(8, r)));
  }
  return e;
}

export const MapView = forwardRef<MapHandle, Props>(function MapView(p, ref) {
  const el = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const [ready, setReady] = useState(false);
  const [noGl, setNoGl] = useState(false);
  const feats = useRef<GeoJSON.Feature<GeoJSON.Point>[]>([]);
  const markers = useRef<maplibregl.Marker[]>([]);
  const props = useRef(p);
  props.current = p;

  const fit = (animate = true) => {
    const m = map.current, q = props.current;
    if (!m) return;
    const b = q.fitBox ?? q.bbox;
    m.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: PAD, duration: animate ? 500 : 0 });
  };

  useImperativeHandle(ref, () => ({
    zoomBy: (d) => map.current?.easeTo({ zoom: map.current.getZoom() + d, duration: 250 }),
    fit: () => fit(),
    flyTo: (lon, lat, dz = 1.6) => map.current?.easeTo({ center: [lon, lat], zoom: Math.min(13, map.current.getZoom() + dz), padding: { left: 0, right: 0, top: 0, bottom: 0 }, duration: 600 }),
  }));

  useEffect(() => {
    const t = props.current.theme;
    const style: maplibregl.StyleSpecification = { version: 8, sources: {}, layers: [] };
    for (const th of ["light", "dark"] as const) {
      const L = MAP_LAYERS[th];
      style.sources[`base-${th}`] = { type: "raster", tiles: tiles(L.base), tileSize: 256, maxzoom: 16 };
      style.sources[`hill-${th}`] = { type: "raster", tiles: tiles(L.hill), tileSize: 256, maxzoom: 16 };
      style.sources[`ref-${th}`] = { type: "raster", tiles: tiles(L.ref), tileSize: 256, maxzoom: 16 };
    }
    for (const th of ["light", "dark"] as const) {
      style.layers.push({ id: `base-${th}`, type: "raster", source: `base-${th}`, paint: th === "dark" ? { "raster-opacity": 0.5, "raster-saturation": -0.6, "raster-contrast": 0.15 } : {}, layout: { visibility: th === t ? "visible" : "none" } });
      style.layers.push({ id: `hill-${th}`, type: "raster", source: `hill-${th}`, paint: { "raster-opacity": th === "light" ? 0.45 : 0.35 }, layout: { visibility: th === t ? "visible" : "none" } });
    }
    let m: maplibregl.Map;
    try {
      m = new maplibregl.Map({ container: el.current!, style, bounds: props.current.bbox, fitBoundsOptions: { padding: PAD }, minZoom: 5, maxZoom: 14, attributionControl: false, dragRotate: false, pitchWithRotate: false });
    } catch {
      // No WebGL2: keep the rest of the app usable and say why the map is missing.
      setNoGl(true);
      return;
    }
    m.touchZoomRotate.disableRotation();
    m.doubleClickZoom.disable();
    m.on("load", () => {
      m.addSource("px", { type: "geojson", data: EMPTY });
      m.addLayer({
        id: "px", type: "circle", source: "px",
        paint: {
          "circle-radius": radiusStops(props.current.spacingDeg) as never,
          "circle-color": colorExpr(t) as never,
          "circle-opacity": ["case", ["==", ["get", "na"], 1], 0, ["match", ["get", "q"], "high", QOP.high, "medium", QOP.medium, QOP.low]] as never,
          "circle-stroke-width": 0,
          "circle-stroke-color": t === "dark" ? "rgba(250,250,250,0.55)" : "rgba(24,24,27,0.55)",
        },
      });
      for (const th of ["light", "dark"] as const) {
        m.addSource(`ref-${th}-s`, { type: "raster", tiles: tiles(MAP_LAYERS[th].ref), tileSize: 256, maxzoom: 16 });
        m.addLayer({ id: `ref-${th}`, type: "raster", source: `ref-${th}-s`, paint: { "raster-opacity": th === "dark" ? 0.75 : 0.9 }, layout: { visibility: th === t ? "visible" : "none" } });
      }
      m.addSource("hover", { type: "geojson", data: EMPTY });
      m.addLayer({ id: "hover", type: "circle", source: "hover", paint: { "circle-radius": 8, "circle-color": "rgba(0,0,0,0)", "circle-stroke-width": 1.5, "circle-stroke-color": t === "dark" ? "rgba(250,250,250,0.9)" : "rgba(24,24,27,0.85)" } });
      m.addSource("sel", { type: "geojson", data: EMPTY });
      m.addLayer({ id: "sel-halo", type: "circle", source: "sel", paint: { "circle-radius": 11, "circle-color": "rgba(0,0,0,0)", "circle-stroke-width": 5, "circle-stroke-color": t === "dark" ? "#000" : "#fff" } });
      m.addLayer({ id: "sel", type: "circle", source: "sel", paint: { "circle-radius": 11, "circle-color": "rgba(0,0,0,0)", "circle-stroke-width": 2.5, "circle-stroke-color": t === "dark" ? "#fff" : "#161a33" } });
      m.addSource("rings", { type: "geojson", data: EMPTY });
      m.addLayer({ id: "rings-fill", type: "fill", source: "rings", paint: { "fill-color": "#4357c9", "fill-opacity": ["case", ["get", "on"], 0.14, 0] as never } });
      m.addLayer({ id: "rings-line", type: "line", source: "rings", paint: { "line-color": ["get", "c"] as never, "line-width": ["case", ["get", "on"], 2, 1.5] as never, "line-dasharray": [3, 2] } });
      m.addSource("poly", { type: "geojson", data: EMPTY });
      m.addLayer({ id: "poly-fill", type: "fill", source: "poly", filter: ["==", ["geometry-type"], "Polygon"], paint: { "fill-color": "#4357c9", "fill-opacity": 0.12 } });
      m.addLayer({ id: "poly-line", type: "line", source: "poly", filter: ["!=", ["geometry-type"], "Point"], paint: { "line-color": "#4357c9", "line-width": 2 }, layout: { "line-join": "round" } });
      m.addLayer({ id: "poly-pts", type: "circle", source: "poly", filter: ["==", ["geometry-type"], "Point"], paint: { "circle-radius": ["case", ["get", "first"], 8, 5.5] as never, "circle-color": "#fff", "circle-stroke-width": 2, "circle-stroke-color": "#4357c9" } });

      m.on("mousemove", "px", (e) => {
        const f = e.features?.[0];
        if (!f || props.current.drawPts) return props.current.onHover(null);
        props.current.onHover({ id: f.properties!.id as number, x: e.point.x, y: e.point.y });
      });
      m.on("mouseleave", "px", () => props.current.onHover(null));
      m.on("click", (e) => {
        const q = props.current;
        if (q.drawPts) {
          const first = q.drawPts[0];
          let closing = false;
          if (first && q.drawPts.length >= 3) { const fp = m.project(first); closing = Math.hypot(fp.x - e.point.x, fp.y - e.point.y) < 12; }
          q.onDrawClick(e.lngLat.lng, e.lngLat.lat, closing);
          return;
        }
        const hit = m.queryRenderedFeatures([[e.point.x - 4, e.point.y - 4], [e.point.x + 4, e.point.y + 4]], { layers: ["px"] });
        if (hit.length) q.onSelect(hit[0].properties!.id as number);
      });
      setReady(true);
    });
    map.current = m;
    return () => { markers.current.forEach((x) => x.remove()); m.remove(); };
  }, []);

  // pixel features: rebuilt when the pixel set changes, values updated in place
  useEffect(() => {
    if (!ready || !p.pixels) return;
    const px = p.pixels;
    feats.current = px.id.map((id, i) => ({ type: "Feature", geometry: { type: "Point", coordinates: [px.lon[i], px.lat[i]] }, properties: { id, val: 0, na: 0, q: px.quality[i], rel: px.reliable[i] } }));
    (map.current!.getSource("px") as maplibregl.GeoJSONSource).setData({ type: "FeatureCollection", features: feats.current });
    map.current!.setPaintProperty("px", "circle-radius", radiusStops(p.spacingDeg) as never);
  }, [ready, p.pixels, p.spacingDeg]);

  useEffect(() => {
    if (!ready || !p.values) return;
    const f = feats.current;
    if (f.length !== p.values.length) return;
    for (let i = 0; i < f.length; i++) { const v = p.values[i]; f[i].properties!.val = Number.isFinite(v) ? v : 0; f[i].properties!.na = Number.isFinite(v) ? 0 : 1; }
    (map.current!.getSource("px") as maplibregl.GeoJSONSource).setData({ type: "FeatureCollection", features: f });
  }, [ready, p.values, p.pixels]);

  useEffect(() => {
    if (!ready) return;
    const m = map.current!, t = p.theme;
    for (const th of ["light", "dark"] as const)
      for (const id of [`base-${th}`, `hill-${th}`, `ref-${th}`]) m.setLayoutProperty(id, "visibility", th === t ? "visible" : "none");
    m.setPaintProperty("px", "circle-color", colorExpr(t) as never);
    m.setPaintProperty("px", "circle-stroke-color", t === "dark" ? "rgba(250,250,250,0.55)" : "rgba(24,24,27,0.55)");
    m.setPaintProperty("hover", "circle-stroke-color", t === "dark" ? "rgba(250,250,250,0.9)" : "rgba(24,24,27,0.85)");
    m.setPaintProperty("sel", "circle-stroke-color", t === "dark" ? "#fff" : "#161a33");
    m.setPaintProperty("sel-halo", "circle-stroke-color", t === "dark" ? "#000" : "#fff");
  }, [ready, p.theme]);

  useEffect(() => {
    if (ready) map.current!.setFilter("px", p.reliableOnly ? ["==", ["get", "rel"], 1] : null);
  }, [ready, p.reliableOnly]);

  useEffect(() => {
    if (!ready) return;
    const i = p.selId === null || !p.pixels ? -1 : p.pixels.id.indexOf(p.selId);
    const pt: GeoJSON.FeatureCollection = i < 0 ? EMPTY : { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Point", coordinates: [p.pixels!.lon[i], p.pixels!.lat[i]] }, properties: {} }] };
    const m = map.current!;
    (m.getSource("sel") as maplibregl.GeoJSONSource).setData(pt);
    if (i < 0 || reducedMotion()) return;
    // The ring lands on the picked pixel: it starts wide and settles at its normal 11 px.
    let raf = 0;
    const t0 = performance.now(), dur = 380;
    const step = (now: number) => {
      const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3), r = 24 - 13 * e;
      m.setPaintProperty("sel", "circle-radius", r);
      m.setPaintProperty("sel-halo", "circle-radius", r);
      raf = k < 1 ? requestAnimationFrame(step) : 0;
    };
    raf = requestAnimationFrame(step);
    return () => {
      if (!raf) return;
      cancelAnimationFrame(raf);
      try { m.setPaintProperty("sel", "circle-radius", 11); m.setPaintProperty("sel-halo", "circle-radius", 11); } catch { /* map already removed */ }
    };
  }, [ready, p.selId, p.pixels]);

  useEffect(() => { if (ready) fit(); }, [ready, p.fitKey]);

  useEffect(() => {
    if (!ready) return;
    const m = map.current!;
    (m.getSource("rings") as maplibregl.GeoJSONSource).setData({
      type: "FeatureCollection",
      features: p.rings.map((r) => ({ type: "Feature", properties: { c: r.color, on: r.on }, geometry: { type: "Polygon", coordinates: [circlePolygon(r.lon, r.lat, r.radKm)] } })),
    });
    markers.current.forEach((x) => x.remove());
    markers.current = p.rings.map((r) => {
      const b = document.createElement("button");
      b.className = "ring-label";
      b.style.cssText = `display:flex;align-items:center;gap:6px;height:24px;padding:0 9px;border:0;border-radius:999px;font-size:11px;font-weight:500;white-space:nowrap;cursor:pointer;box-shadow:var(--shadow);background:${r.on ? "var(--text)" : "var(--panel)"};color:${r.on ? "var(--panel)" : "var(--text)"};`;
      b.innerHTML = `<span style="width:6px;height:6px;border-radius:50%;background:${r.color}"></span>`;
      b.append(r.label);
      b.onclick = (e) => { e.stopPropagation(); props.current.onRing(r.key); };
      const rad = r.radKm / 110.57;
      return new maplibregl.Marker({ element: b, anchor: "bottom" }).setLngLat([r.lon, r.lat + rad]).addTo(m);
    });
  }, [ready, p.rings]);

  const labelMarker = useRef<maplibregl.Marker | null>(null);
  useEffect(() => {
    if (!ready) return;
    const m = map.current!;
    const feats: GeoJSON.Feature[] = [];
    const drawing = p.drawPts !== null;
    const pts = drawing ? p.drawPts! : p.poly ?? [];
    if (pts.length >= 2) feats.push({ type: "Feature", properties: {}, geometry: drawing ? { type: "LineString", coordinates: pts } : { type: "Polygon", coordinates: [[...pts, pts[0]]] } });
    pts.forEach((c, i) => feats.push({ type: "Feature", properties: { first: drawing && i === 0 }, geometry: { type: "Point", coordinates: c } }));
    (m.getSource("poly") as maplibregl.GeoJSONSource).setData({ type: "FeatureCollection", features: feats });
    labelMarker.current?.remove(); labelMarker.current = null;
    if (!drawing && p.poly && p.poly.length >= 3 && p.polyLabel) {
      const d = document.createElement("div");
      d.style.cssText = "padding:3px 10px;border-radius:999px;background:var(--sel);color:#fff;font-size:12px;font-weight:500;white-space:nowrap;pointer-events:none;";
      d.textContent = p.polyLabel;
      const cx = p.poly.reduce((s, c) => s + c[0], 0) / p.poly.length, cy = p.poly.reduce((s, c) => s + c[1], 0) / p.poly.length;
      labelMarker.current = new maplibregl.Marker({ element: d }).setLngLat([cx, cy]).addTo(m);
    }
    m.getCanvas().style.cursor = drawing ? "crosshair" : "";
  }, [ready, p.poly, p.drawPts, p.polyLabel]);

  useEffect(() => {
    if (!ready) return;
    const i = p.hoverId === null || p.hoverId === p.selId || !p.pixels ? -1 : p.pixels.id.indexOf(p.hoverId);
    const pt: GeoJSON.FeatureCollection = i < 0 ? EMPTY : { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Point", coordinates: [p.pixels!.lon[i], p.pixels!.lat[i]] }, properties: {} }] };
    (map.current!.getSource("hover") as maplibregl.GeoJSONSource).setData(pt);
  }, [ready, p.hoverId, p.selId, p.pixels]);

  return (
    <div ref={el} style={{ position: "absolute", inset: 0 }}>
      {noGl && <div role="alert" style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", padding: 40, textAlign: "center", color: "var(--ink-2)" }}>This browser cannot draw the map (WebGL2 is off or unsupported). Try an up-to-date Chrome, Edge, Firefox or Safari.</div>}
    </div>
  );
});
