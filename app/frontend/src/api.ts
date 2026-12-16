import type { AreaResult, ForecastMap, Hotspot, Meta, PixelDetail, Pixels, RankRow } from "./types";

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

export const api = {
  meta: () => get<Meta>("/api/meta"),
  pixels: (area: string) => get<Pixels>(`/api/pixels?area=${area}`),
  pixel: (area: string, id: number) => get<PixelDetail>(`/api/pixel/${area}/${id}`),
  hotspots: (area: string) => get<Hotspot[]>(`/api/hotspots?area=${area}`),
  ranking: (area: string, n = 25) => get<RankRow[]>(`/api/ranking?area=${area}&n=${n}&reliable_only=true`),
  forecastMap: (area: string, kind: "forecast" | "backtest" = "forecast") => get<ForecastMap>(`/api/forecast/${area}?kind=${kind}`),
  csvUrl: (area: string, n = 100) => `/api/ranking.csv?area=${area}&n=${n}&reliable_only=true`,
  async cumulative(area: string): Promise<{ data: Int16Array; rows: number; cols: number }> {
    const r = await fetch(`/api/cumulative/${area}`);
    if (!r.ok) throw new Error(`cumulative ${area}: ${r.status}`);
    const rows = Number(r.headers.get("X-Rows")), cols = Number(r.headers.get("X-Cols"));
    return { data: new Int16Array(await r.arrayBuffer()), rows, cols };
  },
  async area(area: string, polygon: [number, number][]): Promise<AreaResult> {
    const r = await fetch("/api/area", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ area, polygon }) });
    if (!r.ok) throw new Error(`area: ${r.status}`);
    return r.json();
  },
};
