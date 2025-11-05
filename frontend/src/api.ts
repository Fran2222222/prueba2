// src/api.ts

// URL base del backend.
// Si tienes un archivo .env.local con VITE_API_BASE, lo usa.
// Si no, cae por defecto en http://127.0.0.1:8001
const API_BASE =
  import.meta.env.VITE_API_BASE?.trim() || "http://127.0.0.1:8001";

// tipos que usa el front (puedes ampliar si tu backend manda más)
export interface FusionRow {
  datetime?: string;
  station?: string;

  PM25?: number;
  PM10?: number;
  SO2?: number;
  NO2?: number;
  O3?: number;
  CO?: number;

  temp_C?: number;
  wind_ms?: number;
  rh_pct?: number;
  pressure_hPa?: number;
  rain_mm?: number;

  risk_index?: number;
  risk_label?: string;
  confidence?: number;
  disp_mult?: number;

  fuzzy_low?: number;
  fuzzy_med?: number;
  fuzzy_high?: number;

  contrib_pct?: Record<string, number>;

  // si algún día vuelves a activar extras, aquí hay hueco:
  slopes?: { s3?: number; s6?: number; s12?: number };
  p_ex?: number;
  counterfactual?: {
    dominante: string;
    actual?: number;
    objetivo?: number;
    disminuir?: number;
    unidad?: string;
  };
  recommendation?: string;
  who?: string[];
}

export interface FusionMeta {
  station: string;
  rows: number;
  date_from?: string | null;
  date_to?: string | null;
  // si el backend devuelve importances más adelante:
  importances?: Array<{ feature: string; importance: number }>;
}

export interface FusionResponse {
  meta: FusionMeta;
  rows: FusionRow[];
  narrative: string[];
}

// formato rápido que usa el componente
export function fmt(v: unknown, digits = 2): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

export function dash(v?: string): string {
  return v && v.length ? v : "—";
}

// 🚩 ESTA es la función que llama el React
export async function fetchFusion(opts: {
  station: string;
  topk: number;
  who?: boolean;
}): Promise<FusionResponse> {
  const params = new URLSearchParams();
  params.set("station", opts.station);
  params.set("topk", String(opts.topk));
  params.set("who", opts.who ? "1" : "0");

  // 🔴 IMPORTANTE: NO mandamos extras porque tu backend
  // se estaba quejando cuando lo enviábamos.
  // params.set("extras", "1");

  const url = `${API_BASE}/fusion?${params.toString()}`;

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}`);
  }

  const data = (await resp.json()) as FusionResponse;
  return data;
}
