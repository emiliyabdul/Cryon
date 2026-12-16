import { useEffect, useRef, useState } from "react";
import { Brand } from "../components/Brand";
import { Icon } from "../Cards";
import { RESULTS } from "../data/results";
import { drawField } from "../lib/field";
import { fmtV, GRAD, vColor, type Theme } from "../lib/colors";
import { reducedMotion } from "../lib/util";
import type { Pixels, RankRow } from "../types";

interface Props {
  theme: Theme; px: Pixels | null; top: RankRow | null; passes: number; areaName: string;
  onOpen: () => void; onHow: () => void; onTheme: () => void;
}

const GRAY = { high: 70, medium: 140, low: 200 } as const;

/** Landing view: the story in one screen, and a draggable seam comparing signal quality with ground velocity. */
export function Intro({ theme, px, top, passes, areaName, onOpen, onHow, onTheme }: Props) {
  const cv = useRef<HTMLCanvasElement>(null), scene = useRef<HTMLDivElement>(null);
  const [swipe, setSwipe] = useState(1), [reveal, setReveal] = useState<number | null>(0), [dragged, setDragged] = useState(false);
  const [callout, setCallout] = useState<[number, number] | null>(null);
  const [size, setSize] = useState(0);

  useEffect(() => {
    const ro = new ResizeObserver(() => setSize((s) => s + 1));
    if (scene.current) ro.observe(scene.current);
    return () => ro.disconnect();
  }, []);

  // radar-sweep reveal, then the seam glides to its resting place
  useEffect(() => {
    if (!px) return;
    if (reducedMotion()) { setReveal(null); setSwipe(0.42); return; }
    let raf = 0; const t0 = performance.now(), ease = (t: number) => 1 - Math.pow(1 - t, 4);
    const step = (now: number) => {
      const t = (now - t0) / 1500;
      if (t < 1) { setReveal(ease(t) * 1.05); raf = requestAnimationFrame(step); return; }
      setReveal(null);
      const t1 = (now - t0 - 1500) / 1100;
      if (t1 < 1) { setSwipe((s) => (dragged ? s : 1 - 0.58 * ease(Math.max(0, t1)))); raf = requestAnimationFrame(step); }
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [px]);

  useEffect(() => {
    if (!px || !cv.current) return;
    const bg = getComputedStyle(cv.current).getPropertyValue("--panel").trim() || "#fff";
    const P = drawField(cv.current, px, {
      bg, swipe, reveal, zoom: 1.22, dx: -30, pad: 30, dot: 1.9, lowAlpha: 0.5,
      color: (v) => vColor(v * 2.5, theme),
      // left of the seam: shade by the pixel's signal quality, not by its velocity
      gray: (i) => { const k = GRAY[px.quality[i]] ?? 200, c = theme === "dark" ? 255 - k : k; return `rgb(${c},${c},${c + 8})`; },
    });
    setCallout(top ? P(top.lon, top.lat) : null);
  }, [px, swipe, reveal, theme, top, size]);

  const move = (e: React.PointerEvent) => { const r = scene.current!.getBoundingClientRect(); setSwipe(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width))); };
  const nPx = px ? px.id.length.toLocaleString("en-US") : "…";
  const T = RESULTS.transfer;

  return (
    <main className="intro" style={{ position: "absolute", inset: 0 }}>
      <div className="intro-copy">
        <div className="intro-top">
          <span style={{ viewTransitionName: "brand" }}><Brand size={26} /></span>
          <button className="btn icon-btn" onClick={onTheme} aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}><Icon n={theme === "dark" ? "light_mode" : "dark_mode"} s={20} /></button>
        </div>
        <h1><span className="ln"><span>See the ground</span></span><span className="ln"><span><em>move</em> before</span></span><span className="ln"><span>it matters.</span></span></h1>
        <p className="lede">Cryon reads six years of Sentinel‑1 radar over western Azerbaijan, finds the land that is sinking or rising, and forecasts the next 12 to 180 days, next to an honest baseline.</p>
        <div className="facts-list">
          <p><b>{nPx}</b><span>radar pixels over {areaName}, {passes} passes, one every 12 days.</span></p>
          <p><b>≈ {RESULTS.v2.skillA.toFixed(0)} %</b><span>lower error than the best simple forecast on the cleaned data. Small, and not robust: with test dates resampled it holds in {RESULTS.robust.holds} of {RESULTS.robust.cases} cases.</span></p>
          <p><b>{T.ratio.toFixed(3)}</b><span>error ratio when the Ganja‑trained model is moved to Nakhchivan, under the 1.10 limit: it transfers.</span></p>
        </div>
        <div className="intro-cta">
          <button className="btn pill-btn pri" onClick={onOpen}>Open the live map <Icon n="arrow_forward" s={19} style={{}} /></button>
          <button className="btn pill-btn sec" onClick={onHow}>How it works</button>
        </div>
      </div>
      <div ref={scene} className="scene" aria-label="Drag to compare signal quality with ground velocity"
        onPointerDown={(e) => { setDragged(true); setReveal(null); e.currentTarget.setPointerCapture(e.pointerId); move(e); }}
        onPointerMove={(e) => e.currentTarget.hasPointerCapture(e.pointerId) && move(e)}>
        <canvas ref={cv} />
        {!px && <div className="scene-loading">Loading 8,000+ radar pixels…</div>}
        <span className="scene-tag l">Signal quality</span><span className="scene-tag r">Ground velocity</span>
        <div className="seam" style={{ left: `${swipe * 100}%` }}><i><Icon n="code" s={22} /></i></div>
        {callout && top && (
          <div className="callout" style={{ left: callout[0] > (scene.current?.clientWidth ?? 9999) - 240 ? callout[0] - 18 - 222 : callout[0] + 18, top: callout[1] - 26 }}>
            <span className="dot" /><div><b>{fmtV(top.velocity_mm_yr)} mm/yr</b><br /><span style={{ color: "var(--ink-3)" }}>Pixel A/{top.pixel_id} · fastest reliable</span></div>
          </div>
        )}
        <div className="scene-hint" style={{ opacity: dragged ? 0 : 1 }}>Drag to compare</div>
        <div className="scene-legend">
          <div style={{ width: 280 }}>Away from satellite (sinking) · toward<div className="ramp" style={{ background: GRAD[theme] }} /></div>
          <div>COMET‑LiCSAR · Sentinel‑1 · 2017–2022</div>
        </div>
      </div>
    </main>
  );
}
