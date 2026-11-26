"use client";

import { useEffect, useState } from "react";

import Table from "@/components/Table";
import { api, type Results, type Row } from "@/lib/api";
import { POLICY_LABEL } from "@/lib/sim";

// Saved experiment results (python run_stage3.py --scenario all --seeds 10). Not recomputed here.
export default function ResultsPage() {
  const [res, setRes] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [metric, setMetric] = useState("handover_mean");
  useEffect(() => {
    api.results().then(setRes).catch((e: Error) => setError(e.message));
  }, []);
  if (error) return <div className="error">{error}</div>;
  if (!res) return <div className="loading">Loading results…</div>;
  if (!res.stage3_summary) return <div className="error">No Stage 3 results yet. Run: python run_stage3.py --scenario all --seeds 10</div>;

  const summary = res.stage3_summary.map((r) => ({ ...r, policy: POLICY_LABEL[String(r.policy)] ?? r.policy }));
  const paired = (res.stage3_paired ?? []).filter((r) => r.metric === metric);
  const sig = (r: Row) => {
    const p = r.wilcoxon_p as number | null;
    const d = r.mean_diff as number;
    if (p === null || p >= 0.05) return "";
    return d < 0 ? "better" : "worse";
  };
  const fig = (name: string, caption: string) =>
    res.figures.includes(name) && (
      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={api.figureUrl(name)} alt={caption} />
        <figcaption>{caption}</figcaption>
      </figure>
    );

  return (
    <div className="page narrow">
      <h2>Experiment results (Stage 3)</h2>
      <p>
        Five policies, five scenarios, 20 test seeds each (seeds 1–20). Every policy faces identical calls, traffic luck and
        hospital walk-ins for a given seed. RESQ-X settings (β, flag thresholds) were chosen on separate tuning seeds 101–105.
      </p>

      <h3>Paired comparison: RESQ-X minus baseline</h3>
      <label className="small">
        Metric{" "}
        <select value={metric} onChange={(e) => setMetric(e.target.value)}>
          {["handover_mean", "handover_p95", "resp_mean", "resp_p90", "hosp_wait_mean", "unserved_pct", "regret_mean"].map((m) => (
            <option key={m}>{m}</option>
          ))}
        </select>
      </label>
      <Table
        rows={paired}
        highlight={sig}
        columns={[
          { key: "scenario", label: "Scenario" },
          { key: "vs", label: "RESQ-X vs" },
          { key: "mean_diff", label: "Mean difference", digits: 2, title: "negative = RESQ-X better" },
          { key: "ci95", label: "± 95% CI", digits: 2 },
          { key: "better_in_seeds", label: "Seeds better", digits: 0 },
          { key: "worse_in_seeds", label: "Seeds worse", digits: 0 },
          { key: "wilcoxon_p", label: "Wilcoxon p", digits: 3 },
        ]}
      />
      <p className="muted small">
        Green / red rows: significant at p &lt; 0.05 (green = RESQ-X better). Not significant does not mean no effect.
      </p>
      {fig("stage3_sensitivity.png", "Sensitivity: RESQ-X minus Nearest when our assumptions are wrong (10 seeds per variant)")}

      <h3>All policies (mean across seeds)</h3>
      <Table
        rows={summary}
        columns={[
          { key: "scenario", label: "Scenario" },
          { key: "policy", label: "Policy" },
          { key: "resp_mean", label: "Response" },
          { key: "resp_p90", label: "Resp P90" },
          { key: "handover_mean", label: "Handover" },
          { key: "handover_p95", label: "Hand. P95" },
          { key: "hosp_wait_mean", label: "Hosp. wait" },
          { key: "unserved_pct", label: "Unserved %" },
          { key: "regret_mean", label: "Regret" },
          { key: "differs_from_nearest_pct", label: "≠ nearest %" },
          { key: "decision_ms_mean", label: "Decision ms", digits: 0 },
        ]}
      />
      <p className="muted small">Minutes unless stated. P5 Oracle knows the future and is an upper bound, not a real policy.</p>

      <div className="figures">
        {fig("stage3_handover_mean.png", "Mean time-to-handover by policy (95% CI)")}
        {fig("stage3_handover_p95.png", "P95 time-to-handover by policy")}
        {fig("stage3_hosp_wait_mean.png", "Mean hospital wait by policy")}
        {fig("stage3_beta_tradeoff.png", "Risk weight β trade-off on tuning seeds")}
      </div>

      {res.beta_sweep && (
        <>
          <h3>Risk weight β (tuning seeds 101–105)</h3>
          <Table
            rows={res.beta_sweep}
            columns={[
              { key: "scenario", label: "Scenario" },
              { key: "beta", label: "β", digits: 2 },
              { key: "handover_mean", label: "Handover" },
              { key: "handover_p95", label: "Hand. P95" },
              { key: "resp_mean", label: "Response" },
              { key: "regret_mean", label: "Regret" },
            ]}
          />
        </>
      )}
    </div>
  );
}
