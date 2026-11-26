// Client-side replay of a simulation result: where everything is at simulated time t.
// All values come from the backend run; this file only interpolates along the logged routes.

import type { Call, HospitalTimeline, LonLat, SimResult, Track } from "./api";

export type Status = "idle" | "to scene" | "on scene" | "to hospital" | "at hospital" | "returning";
export type RGB = [number, number, number];

export const STATUS_COLOUR: Record<Status, RGB> = {
  idle: [46, 125, 50],
  "to scene": [211, 47, 47],
  "on scene": [245, 124, 0],
  "to hospital": [123, 31, 162],
  "at hospital": [21, 101, 192],
  returning: [117, 117, 117],
};

export const SEV_COLOUR: Record<Call["severity"], RGB> = {
  critical: [183, 28, 28],
  urgent: [239, 108, 0],
  non_urgent: [249, 168, 37],
};

export const SEV_LABEL: Record<Call["severity"], string> = {
  critical: "Critical",
  urgent: "Urgent",
  non_urgent: "Non-urgent",
};

export interface AmbulanceState {
  id: number;
  label: string;
  pos: LonLat;
  status: Status;
  callId: number | null;
  remaining: LonLat[];
}

function upperBound(arr: number[], x: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function ambulanceAt(track: Track, t: number): AmbulanceState {
  for (const leg of track.legs) {
    if (leg.t0 <= t && t < leg.t1) {
      if (leg.path.length === 1) {
        return { id: track.id, label: track.label, pos: leg.path[0], status: leg.status, callId: leg.call_id, remaining: [] };
      }
      const x = (t - leg.t0) / (leg.t1 - leg.t0);
      const i = Math.min(Math.max(upperBound(leg.frac, x) - 1, 0), leg.path.length - 2);
      const span = leg.frac[i + 1] - leg.frac[i];
      const s = span > 0 ? (x - leg.frac[i]) / span : 0;
      const a = leg.path[i];
      const b = leg.path[i + 1];
      const pos: LonLat = [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])];
      return { id: track.id, label: track.label, pos, status: leg.status, callId: leg.call_id, remaining: [pos, ...leg.path.slice(i + 1)] };
    }
  }
  return { id: track.id, label: track.label, pos: track.home, status: "idle", callId: null, remaining: [] };
}

export interface HospitalState {
  busy: number;
  queued: number;
  bays: number;
  level: "ok" | "busy" | "full";
}

export function hospitalAt(h: HospitalTimeline, t: number): HospitalState {
  const i = Math.max(upperBound(h.t, t) - 1, 0);
  const busy = h.busy[i];
  const queued = h.queued[i];
  const occ = busy / h.bays;
  const level = queued > 0 || occ > 0.9 ? "full" : occ >= 0.7 ? "busy" : "ok";
  return { busy, queued, bays: h.bays, level };
}

export const LEVEL_COLOUR: Record<HospitalState["level"], RGB> = {
  ok: [46, 125, 50],
  busy: [239, 108, 0],
  full: [198, 40, 40],
};

export type CallState = "waiting" | "en route" | "on scene" | "to hospital" | "done" | "future";

export function callStateAt(c: Call, t: number): CallState {
  if (c.t_call > t) return "future";
  if (c.t_handover !== null && c.t_handover <= t) return "done";
  if (c.t_dispatch === null || c.t_dispatch > t) return "waiting";
  if (c.t_scene === null || c.t_scene > t) return "en route";
  if (c.t_leave_scene === null || c.t_leave_scene > t) return "on scene";
  return "to hospital";
}

export interface LiveScore {
  arrived: number;
  waiting: number;
  handedOver: number;
  meanResponse: number | null;
  meanHandover: number | null;
}

/** Running scoreboard: only what has happened by time t (all calls, including the warm-up period). */
export function liveScore(calls: Call[], t: number, warmupS = 0): LiveScore {
  const seen = calls.filter((c) => c.t_call <= t && c.t_call >= warmupS);
  const reached = seen.filter((c) => c.t_scene !== null && c.t_scene <= t);
  const handed = seen.filter((c) => c.t_handover !== null && c.t_handover <= t);
  const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  return {
    arrived: seen.length,
    waiting: seen.filter((c) => callStateAt(c, t) === "waiting").length,
    handedOver: handed.length,
    meanResponse: mean(reached.map((c) => ((c.t_scene as number) - c.t_call) / 60)),
    meanHandover: mean(handed.map((c) => ((c.t_handover as number) - c.t_call) / 60)),
  };
}

export function clockAt(sim: SimResult, t: number): string {
  const d = new Date(new Date(sim.start).getTime() + t * 1000);
  return d.toTimeString().slice(0, 5);
}

/** Planned route of a dispatched call (base -> scene -> hospital), taken from the ambulance's logged legs. */
export function routeOf(sim: SimResult, call: Call): { toScene: LonLat[]; toHospital: LonLat[] } | null {
  if (call.ambulance === null) return null;
  const legs = sim.tracks[call.ambulance].legs.filter((l) => l.call_id === call.id);
  const toScene = legs.find((l) => l.status === "to scene")?.path ?? [];
  const toHospital = legs.find((l) => l.status === "to hospital")?.path ?? [];
  return { toScene, toHospital };
}

export const fmt = (x: number | null | undefined, d = 1) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(d);

export const POLICY_LABEL: Record<string, string> = {
  P1_nearest: "P1 Nearest",
  P2_myopic_eta: "P2 Myopic ETA",
  P3_expected_only: "P3 Expected-only",
  P4_resqx: "P4 RESQ-X",
  P5_oracle: "P5 Oracle (upper bound)",
};
