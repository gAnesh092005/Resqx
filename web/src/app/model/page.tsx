"use client";

import { useEffect, useState } from "react";

import Table from "@/components/Table";
import { api, type Results } from "@/lib/api";

// The AI part: XGBoost travel-time model with conformal 90% intervals, trained and tested on NYC EMS data.
export default function ModelPage() {
  const [res, setRes] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.results().then(setRes).catch((e: Error) => setError(e.message));
  }, []);
  if (error) return <div className="error">{error}</div>;
  if (!res) return <div className="loading">Loading model results…</div>;
  const fig = (name: string, caption: string) =>
    res.figures.includes(name) && (
      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={api.figureUrl(name)} alt={caption} />
        <figcaption>{caption}</figcaption>
      </figure>
    );
  const split = res.model_split ?? {};
  return (
    <div className="page narrow">
      <h2>Travel-time model (Stage 2)</h2>
      <p>
        Target: NYC EMS travel time (ambulance assignment to arrival on scene). Data: NYC EMS Incident Dispatch Data, July–September
        2026, split by time. The model learns how much slower than usual a trip is, from hour, day, severity and system load. In the
        simulator this factor is applied to real Bengaluru road times.
      </p>
      <h3>Time split</h3>
      <Table
        rows={Object.entries(split).map(([part, [from, to, n]]) => ({ part, from, to, rows: n }))}
        columns={[
          { key: "part", label: "Part" },
          { key: "from", label: "From" },
          { key: "to", label: "To" },
          { key: "rows", label: "Rows", digits: 0 },
        ]}
      />
      <p className="muted small">train = fit, es = early stopping, cal = conformal calibration, test = reported once.</p>
      {res.model_metrics && (
        <>
          <h3>Test-set accuracy (seconds)</h3>
          <Table
            rows={res.model_metrics}
            highlight={(r) => (String(r.model).includes("XGBoost") ? "row-chosen" : "")}
            columns={[
              { key: "model", label: "Model" },
              { key: "MAE_s", label: "MAE" },
              { key: "RMSE_s", label: "RMSE" },
              { key: "MedAPE_pct", label: "Median % error" },
              { key: "coverage90_pct", label: "90% interval coverage" },
              { key: "mean_width_s", label: "Interval width", digits: 0 },
            ]}
          />
          <p className="muted small">
            XGBoost beats both baselines, but only by about 5% over the median baseline: NYC removes exact incident locations, so
            trip distance is unknown and most variation stays unexplained. The intervals are well calibrated but wide.
          </p>
        </>
      )}
      {res.coverage_by_group && (
        <>
          <h3>Interval coverage by group (target 90%)</h3>
          <Table
            rows={res.coverage_by_group}
            columns={[
              { key: "group", label: "Hour band _ severity" },
              { key: "n", label: "Test calls", digits: 0 },
              { key: "coverage_pct", label: "Coverage % (transfer model)" },
              { key: "coverage_pct_full_model", label: "Coverage % (full model)" },
            ]}
          />
          <p className="muted small">Hour bands 0 = 00–06, 1 = 06–12, 2 = 12–18, 3 = 18–24. Severity 0 = critical, 1 = urgent, 2 = non-urgent.</p>
        </>
      )}
      <div className="figures">
        {fig("stage2_pred_vs_actual.png", "Predicted vs actual travel time (NYC test set)")}
        {fig("stage2_residuals.png", "Residuals of the transfer model")}
        {fig("stage2_feature_importance.png", "Feature importance")}
      </div>
    </div>
  );
}
