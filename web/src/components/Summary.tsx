"use client";

import type { SimResult } from "@/lib/api";
import { fmt, liveScore } from "@/lib/sim";

export function LiveScoreboard({ sims, t, labels }: { sims: SimResult[]; t: number; labels: string[] }) {
  const scores = sims.map((s) => liveScore(s.calls, t));
  const rows: [string, (i: number) => string][] = [
    ["Calls so far", (i) => String(scores[i].arrived)],
    ["Waiting for ambulance now", (i) => String(scores[i].waiting)],
    ["Handed over", (i) => String(scores[i].handedOver)],
    ["Mean response so far (min)", (i) => fmt(scores[i].meanResponse)],
    ["Mean time-to-handover so far (min)", (i) => fmt(scores[i].meanHandover)],
  ];
  return (
    <div className="panel">
      <h3>Live scoreboard</h3>
      <table className="grid">
        <thead>
          <tr>
            <th />
            {labels.map((l) => (
              <th key={l}>{l}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, f]) => (
            <tr key={name}>
              <td>{name}</td>
              {sims.map((_, i) => (
                <td key={i}>{f(i)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">
        Counts what has happened by the current simulated time, all calls. The end-of-run metrics below leave out the first 30
        minutes (warm-up), as in the experiments.
      </p>
    </div>
  );
}

const FINAL: [string, string][] = [
  ["calls", "Calls (after warm-up)"],
  ["resp_mean", "Mean response (min)"],
  ["resp_p90", "P90 response (min)"],
  ["crit_resp_mean", "Mean critical response (min)"],
  ["handover_mean", "Mean time-to-handover (min)"],
  ["handover_p95", "P95 time-to-handover (min)"],
  ["hosp_wait_mean", "Mean hospital wait (min)"],
  ["unserved_pct", "Unserved (> 30 min or never) %"],
  ["regret_mean", "Mean regret (min)"],
  ["differs_from_nearest_pct", "Different from nearest %"],
  ["low_confidence_pct", "Low-confidence flags %"],
  ["decision_ms_mean", "Decision time (ms)"],
];

// Only these are coloured green/red; for the others "lower" is not simply better.
const LOWER_IS_BETTER = new Set(["resp_mean", "resp_p90", "crit_resp_mean", "handover_mean", "handover_p95",
  "hosp_wait_mean", "unserved_pct", "regret_mean"]);

export function FinalSummary({ sims, labels }: { sims: SimResult[]; labels: string[] }) {
  return (
    <div className="panel">
      <h3>End-of-run metrics (this seed)</h3>
      <table className="grid">
        <thead>
          <tr>
            <th />
            {labels.map((l) => (
              <th key={l}>{l}</th>
            ))}
            {sims.length === 2 && <th>Difference</th>}
          </tr>
        </thead>
        <tbody>
          {FINAL.map(([k, name]) => {
            const v = sims.map((s) => s.summary[k] ?? null);
            const d = v.length === 2 && v[0] !== null && v[1] !== null ? v[1] - v[0] : null;
            return (
              <tr key={k}>
                <td>{name}</td>
                {v.map((x, i) => (
                  <td key={i}>{fmt(x, k === "calls" ? 0 : 1)}</td>
                ))}
                {sims.length === 2 && (
                  <td className={d === null || !LOWER_IS_BETTER.has(k) ? "" : d < 0 ? "better" : d > 0 ? "worse" : ""}>
                    {d === null ? "–" : (d > 0 ? "+" : "") + fmt(d)}
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="muted small">
        One seed only. Conclusions need many seeds: see the Results page (10 seeds, paired tests). For time metrics, a negative
        difference means the second policy was faster.
      </p>
    </div>
  );
}
