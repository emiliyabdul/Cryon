export interface Place { name: string; lat: number; lon: number; kind: string }
export interface AreaMeta { name: string; bbox: [number, number, number, number] }
export interface Meta {
  synthetic: boolean;
  data_notice: string | null;
  disclaimer: string;
  attribution: string;
  los_note: string;
  areas: Record<string, AreaMeta>;
  places: Record<string, { name: string; full: string; places: Place[]; poly: [number, number][]; polyName: string }>;
  epochs: Record<string, { start: string; end: string; n: number }>;
  horizons: number[];
  step_days: number;
  window?: number;
  dates: Record<string, [string, string]>;
  model: { type: string; seed: number; val_mae_mm: number; trained_on: string; note: string };
  baseline: Record<string, { family: string; param: number | null }>;
  band: { quantile: number; mm_per_horizon: Record<string, number[]> };
  backtest_label: string;
}

export interface Pixels {
  id: number[]; lon: number[]; lat: number[]; v: number[];
  quality: ("high" | "medium" | "low")[]; reliable: number[]; split: string[];
}

export interface Forecast {
  origin_date: string; dates: string[]; horizons: number[]; last_value_mm: number;
  model_mm: (number | null)[]; baseline_mm: (number | null)[]; lo_mm: (number | null)[]; hi_mm: (number | null)[];
  observed_mm?: (number | null)[];
}

export interface PixelDetail {
  area: string; pixel_id: number; lon: number; lat: number; velocity_mm_yr: number; quality_flag: string;
  quality: number; reliable: boolean; split: string;
  history: { dates: string[]; disp_mm: (number | null)[]; filled: boolean[] };
  backtest: Forecast | null; forecast: Forecast | null;
}

export interface VStats { n: number; rel: number; mean: number; p05: number; p25: number; p50: number; p75: number; p95: number; min: number; max: number }
export interface GroupSeries {
  dates: string[]; mean_mm: (number | null)[]; lo_mm: (number | null)[]; hi_mm: (number | null)[]; forecast: Forecast | null;
}
export interface Hotspot {
  key: number; id: string; name: string; kind: "Subsiding" | "Uplift"; lon: number; lat: number; radKm: number; km2: number;
  stats: VStats; members: { id: number; v: number; quality: "high" | "medium" | "low" }[]; series: GroupSeries | null;
}
export interface AreaResult { area: string; km2: number; stats: VStats; pixel_ids: number[]; series: GroupSeries | null }
export interface RankRow { pixel_id: number; lon: number; lat: number; velocity_mm_yr: number; quality: number; quality_flag: string; split: string }

/** /api/forecast/{area}: change from each pixel's last value, [horizon][pixel] in /api/pixels order. */
export interface ForecastMap {
  kind: "forecast" | "backtest"; origin_date: string | null; horizons: number[]; dates: string[];
  model: (number | null)[][]; lo: (number | null)[][]; hi: (number | null)[][]; baseline: (number | null)[][]; observed: (number | null)[][];
}
