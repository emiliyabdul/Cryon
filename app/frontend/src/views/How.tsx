import { useEffect, useMemo, useRef, useState } from "react";
import { Brand } from "../components/Brand";
import { Chart } from "../Chart";
import { Icon } from "../Cards";
import { RESULTS } from "../data/results";
import { toFc, type ChartIn } from "../lib/chart";
import { fmtV, toT, type Theme } from "../lib/colors";
import type { Meta, PixelDetail } from "../types";

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null), [w, setW] = useState(560);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    if (ref.current) ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

interface Props { theme: Theme; meta: Meta; d: PixelDetail | null; onOpen: () => void; onBack: () => void; onTheme: () => void }

/** "How it works": five scroll-revealed steps from a radar pass to a checked forecast. */
export function How({ theme, meta, d, onOpen, onBack, onTheme }: Props) {
  const root = useRef<HTMLDivElement>(null), steps = useRef<HTMLDivElement>(null), fill = useRef<HTMLElement>(null);
  const [inView, setIn] = useState<Set<number>>(new Set());
  const [c1, w1] = useWidth<HTMLDivElement>(), [c2, w2] = useWidth<HTMLDivElement>();
  const passes = meta.epochs.A.n;

  useEffect(() => {
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) setIn((s) => new Set(s).add(Number((e.target as HTMLElement).dataset.i))); }), { root: root.current, threshold: 0.35 });
    steps.current?.querySelectorAll(".step").forEach((s) => io.observe(s));
    const onScroll = () => {
      const r = steps.current!.getBoundingClientRect();
      const p = Math.max(0, Math.min(1, (innerHeight * 0.55 - r.top) / (r.height - 120)));
      if (fill.current) fill.current.style.height = `${p * 100}%`;
    };
    root.current?.addEventListener("scroll", onScroll, { passive: true });
    return () => { io.disconnect(); root.current?.removeEventListener("scroll", onScroll); };
  }, []);

  const hist = useMemo<ChartIn | null>(() => {
    if (!d) return null;
    const t = d.history.dates.map(toT);
    return { W: w1, H: 320, t0: t[0], t, y: d.history.disp_mm, filled: d.history.filled, fc: toFc(d.forecast), dash: "5 3" };
  }, [d, w1]);
  const win = useMemo<ChartIn | null>(() => {
    if (!d) return null;
    const t = d.history.dates.map(toT), n = t.length, w = meta.window ?? 30;
    return { W: w2, H: 320, t0: t[Math.max(0, n - w - 20)], t, y: d.history.disp_mm, filled: d.history.filled, fc: toFc(d.forecast), dash: "5 3", win: [t[Math.max(0, n - w)], t[n - 1]] };
  }, [d, w2, meta.window]);

  const A = RESULTS.areaA, B = RESULTS.areaB, T = RESULTS.transfer, V2 = RESULTS.v2;
  const gx = (v: number) => `${((v - 0.95) / 0.2) * 100}%`;
  const on = (i: number) => (inView.has(i) ? "step in" : "step");
  const total = d ? d.history.disp_mm.filter((v) => v !== null).slice(-1)[0] ?? 0 : 0;

  return (
    <div ref={root} className="how" style={{ position: "absolute", inset: 0 }}>
      <header className="how-bar">
        <span style={{ viewTransitionName: "brand" }}><Brand size={24} onClick={onBack} label="Cryon, back to start" /></span>
        <span className="grow" />
        <button className="btn icon-btn" onClick={onTheme} aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}><Icon n={theme === "dark" ? "light_mode" : "dark_mode"} s={20} /></button>
        <button className="btn pill-btn sec" onClick={onBack}>Back</button>
        <button className="btn pill-btn pri" onClick={onOpen}>Open the live map <Icon n="arrow_forward" s={18} /></button>
      </header>
      <section className="how-hero">
        <h2>From a radar pass to a forecast you can check.</h2>
        <p>Cryon follows each patch of ground through six years of satellite passes, learns how it has been moving, and says what the next months may bring. Then it has to prove the forecast beats simple rules of thumb.</p>
      </section>
      <div ref={steps} className="steps">
        <div className="spine"><i ref={fill} /></div>

        <article className={on(0)} data-i={0}>
          <div className="txt"><h3>A satellite passes every 12 days.</h3>
            <p>Sentinel‑1 flies over western Azerbaijan on the same ascending track and measures its distance to the ground by radar, to within millimetres.</p>
            <p>From {meta.epochs.A.start} to {meta.epochs.A.end} that is {passes} passes. COMET‑LiCSAR turns pairs of passes into interferograms; Cryon inverts them into a time series per pixel.</p></div>
          <div className="vis"><div className="head">Sentinel‑1 · frame 174A, ascending · every 12 days</div>
            <div className="orb"><Icon n="satellite_alt" s={30} /></div>
            <div className="passes">{Array.from({ length: passes }, (_, i) => <i key={i} style={{ transitionDelay: `${i * 6}ms` }} />)}</div>
            <div className="cap">One bar per pass</div></div>
        </article>

        <article className={on(1)} data-i={1}>
          <div className="txt"><h3>Every pixel becomes a record of movement.</h3>
            <p>Each of the 8,000+ pixels in Area A gets a displacement history: how far the ground moved towards or away from the satellite since the first pass.</p>
            {d && <p>Pixel A/{d.pixel_id}, the fastest reliable one, has moved {fmtV(total)} mm since 2017, about {fmtV(d.velocity_mm_yr)} mm a year.</p>}</div>
          <div className="vis"><div ref={c1}>{hist && inView.has(1) && <Chart W={w1} H={320} input={hist} showOrigin={false} />}</div><div className="cap">Pixel A/{d?.pixel_id ?? "…"} · line‑of‑sight displacement, mm</div></div>
        </article>

        <article className={on(2)} data-i={2}>
          <div className="txt"><h3>The model reads the last year and looks ahead.</h3>
            <p>An LSTM reads the last {meta.window ?? 30} passes of a pixel (about a year, shaded) and forecasts its movement at five horizons, with a 90 % range around each.</p>
            <div className="hz">{["12", "24", "36", "96", "180"].map((h, i) => <span key={h} style={{ transitionDelay: `${0.2 + i * 0.1}s` }}>{h} days</span>)}</div></div>
          <div className="vis"><div ref={c2}>{win && inView.has(2) && <Chart W={w2} H={320} input={win} />}</div><div className="cap">Shaded: what the model reads · right: forecast, 90 % range and baseline (dotted)</div></div>
        </article>

        <article className={on(3)} data-i={3}>
          <div className="txt"><h3>Then it has to beat the simple answer.</h3>
            <p>Every forecast is scored against strong simple baselines on a test set that was locked before training and scored once. Lower error is better.</p>
            <p>On the noisier v1 data the LSTM is ahead in both areas, by 0.2 to 0.3 mm. On the cleaner v2 data the margin shrinks to +{V2.skillA.toFixed(1)} % and +{V2.skillB.toFixed(1)} %.</p>
            <p>An honest caveat: the test year has only 13 forecast dates. Resampling them too, the gain stays above zero in {RESULTS.robust.holds} of {RESULTS.robust.cases} cases. The model matches or slightly beats simple rules; noise, not model size, sets the limit.</p></div>
          <div className="vis"><div className="cmp">
            <h4>Area A · Ganja–Mingachevir · error over 12–36 days, mm</h4>
            <div className="row"><span>LSTM</span><div className="bar m" style={{ width: `${(A.lstm / 7) * 100}%` }} /><b>{A.lstm}</b></div>
            <div className="row"><span>Best baseline</span><div className="bar b" style={{ width: `${(A.baseline / 7) * 100}%`, transitionDelay: ".15s" }} /><b>{A.baseline}</b></div>
            <h4>Area B · Nakhchivan</h4>
            <div className="row"><span>LSTM</span><div className="bar m" style={{ width: `${(B.lstm / 7) * 100}%`, transitionDelay: ".3s" }} /><b>{B.lstm}</b></div>
            <div className="row"><span>Best baseline</span><div className="bar b" style={{ width: `${(B.baseline / 7) * 100}%`, transitionDelay: ".45s" }} /><b>{B.baseline}</b></div>
          </div><div className="cap">Test split, v1 data · skill +{A.skill} % (A) and +{B.skill} % (B)</div></div>
        </article>

        <article className={on(4)} data-i={4}>
          <div className="txt"><h3>Trained in Ganja, tested in Nakhchivan.</h3>
            <p>The model trained only on Area A runs on Area B, about 180 km away, without retraining. If its error grows by less than 10 % compared with a model trained on B, it transfers.</p>
            <p>It grows by {((T.ratio - 1) * 100).toFixed(1)} % (v1) and {((V2.transfer - 1) * 100).toFixed(1)} % (v2).</p></div>
          <div className="vis"><div className="bigval">{T.ratio.toFixed(3)}</div><div style={{ color: "var(--ink-2)" }}>error ratio: A model on B ÷ B model on B</div>
            <div className="gauge"><div className="track" /><div className="lim" style={{ left: gx(T.limit) }}><span>limit {T.limit.toFixed(2)}</span></div><div className="val" style={{ left: inView.has(4) ? gx(T.ratio) : "0%" }} />
              <div className="ticks"><span>0.95</span><span>1.00</span><span>1.05</span><span>1.10</span><span>1.15</span></div></div>
            <div className="cap">95 % CI {T.ciLo} – {T.ciHi}</div></div>
        </article>
      </div>
      <section className="how-foot"><div className="band"><div><h3>Explore it yourself.</h3><p>Find the fastest moving ground, play six years of motion, draw an area and download its statistics. {meta.disclaimer}</p></div>
        <button className="btn pill-btn pri" onClick={onOpen}>Open the live map <Icon n="arrow_forward" s={18} /></button></div></section>
      <div className="fine"><span>{meta.attribution}</span><span>Team 20 · Emiliya Abdulhalimova, Aygun Asvarova, Murad Bagirzade, Kanan Karimli</span></div>
    </div>
  );
}
