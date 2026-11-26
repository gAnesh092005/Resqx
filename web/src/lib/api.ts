// Types and fetch helpers for the RESQ-X FastAPI backend (see resqx/src/api/main.py).

export type LonLat = [number, number];

export interface Meta {
  disclaimer: string;
  attribution: string;
  center: { lat: number; lon: number };
  scenarios: { id: string; description: string }[];
  policies: { id: string; description: string }[];
  hospitals: { id: string; name: string; lat: number; lon: number; bays: number }[];
  bases: { id: string; name: string; synthetic: boolean; lat: number; lon: number }[];
  fleet: number;
  shift: { start_hour: number; hours: number; drain_hours: number; display_date: string };
  resqx: Record<string, number | string>;
}

export interface Leg {
  t0: number;
  t1: number;
  status: "to scene" | "on scene" | "to hospital" | "at hospital" | "returning";
  call_id: number;
  path: LonLat[];
  frac: number[];
}

export interface Track {
  id: number;
  label: string;
  base: string;
  home: LonLat;
  legs: Leg[];
}

export interface HospitalTimeline {
  id: string;
  name: string;
  bays: number;
  t: number[];
  busy: number[];
  queued: number[];
}

export interface Candidate {
  amb: number;
  hosp: number;
  E: number;
  P90: number;
  CVaR: number;
  score: number;
  resp_E: number;
  wait_E: number;
}

export interface Call {
  id: number;
  severity: "critical" | "urgent" | "non_urgent";
  pos: LonLat;
  clock: string;
  t_call: number;
  t_dispatch: number | null;
  t_scene: number | null;
  t_leave_scene: number | null;
  t_hosp: number | null;
  t_bay: number | null;
  t_handover: number | null;
  t_back: number | null;
  response_min: number | null;
  to_handover_min: number | null;
  hosp_wait_min: number | null;
  wait_dispatch_min: number | null;
  regret_min: number | null;
  hindsight_T_min: number | null;
  hindsight_best_T_min: number | null;
  pred_scene_min: number | null;
  pred_scene_lo_min: number | null;
  pred_scene_hi_min: number | null;
  true_scene_drive_min: number | null;
  rx_E_min: number | null;
  rx_P90_min: number | null;
  rx_CVaR_min: number | null;
  rx_nearest_E_min: number | null;
  rx_nearest_CVaR_min: number | null;
  rx_gap_pct: number | null;
  rx_win_prob: number | null;
  ambulance: number | null;
  hospital: number | null;
  near_ambulance: number | null;
  near_hospital: number | null;
  base: number | null;
  near_base: number | null;
  differs_from_nearest: boolean | null;
  rx_low_confidence: boolean | null;
  rx_close_call: boolean | null;
  rx_uncertain: boolean | null;
  explanation: string | null;
  candidates: Candidate[] | null;
  near_route?: { to_scene: LonLat[]; to_hospital: LonLat[] };
}

export type Summary = Record<string, number | null>;

export interface SimResult {
  scenario: string;
  seed: number;
  policy: string;
  policy_description: string;
  horizon: number;
  shift_end: number;
  last_event: number;
  start: string;
  summary: Summary;
  tracks: Track[];
  hospitals: HospitalTimeline[];
  calls: Call[];
}

export interface CompareResult {
  scenario: string;
  seed: number;
  policy_a: string;
  policy_b: string;
  rows: { metric: string; a: number | null; b: number | null; diff: number | null }[];
}

export type Row = Record<string, number | string | null>;

export interface Results {
  stage3_summary: Row[] | null;
  stage3_paired: Row[] | null;
  beta_sweep: Row[] | null;
  flag_tuning: Row[] | null;
  model_metrics: Row[] | null;
  coverage_by_group: Row[] | null;
  model_split: Record<string, [string, string, number]> | null;
  figures: string[];
}

export interface RoadsGeoJSON {
  type: "FeatureCollection";
  features: { type: "Feature"; properties: object; geometry: { type: "LineString"; coordinates: LonLat[] } }[];
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new Error("Cannot reach the RESQ-X API. Start it with: uvicorn src.api.main:app --port 8000");
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    if (res.status >= 500) detail += " (is the API running on port 8000?)";
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

const post = (body: object): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  meta: () => request<Meta>("/api/meta"),
  roads: () => request<RoadsGeoJSON>("/api/roads"),
  simulate: (scenario: string, seed: number, policy: string) =>
    request<SimResult>("/api/simulate", post({ scenario, seed, policy })),
  compare: (scenario: string, seed: number, policy_a: string, policy_b: string) =>
    request<CompareResult>("/api/compare", post({ scenario, seed, policy_a, policy_b })),
  results: () => request<Results>("/api/results"),
  figureUrl: (name: string) => `/api/figures/${encodeURIComponent(name)}`,
};
