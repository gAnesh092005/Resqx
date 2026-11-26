"use client";

import { useEffect, useState } from "react";

import { Legend, RunControls, TimeControls } from "@/components/Controls";
import DecisionPanel from "@/components/DecisionPanel";
import SimMap from "@/components/MapClient";
import { FinalSummary, LiveScoreboard } from "@/components/Summary";
import { api, type SimResult } from "@/lib/api";
import { usePlayback, useStaticData } from "@/lib/hooks";
import { POLICY_LABEL } from "@/lib/sim";

// Side by side: two policies on the SAME seed, so both face identical calls, traffic luck and hospital load.
export default function ComparePage() {
  const { data, error: staticError } = useStaticData();
  const [scenario, setScenario] = useState("S3_overload");
  const [seed, setSeed] = useState(1);
  const [policyA, setPolicyA] = useState("P1_nearest");
  const [policyB, setPolicyB] = useState("P4_resqx");
  const [sims, setSims] = useState<[SimResult, SimResult] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const end = sims ? Math.max(sims[0].last_event, sims[1].last_event) : 0;
  const play = usePlayback(end);
  const { setT, setPlaying } = play;

  const start = async (sc = scenario, sd = seed, pa = policyA, pb = policyB) => {
    setLoading(true);
    setError(null);
    setPlaying(false);
    setSelected(null);
    try {
      // Sequential: the API runs one simulation at a time anyway.
      const a = await api.simulate(sc, sd, pa);
      const b = await api.simulate(sc, sd, pb);
      setSims([a, b]);
      setT(0);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  // Demo links: /compare?scenario=S3_overload&seed=1&a=P1_nearest&b=P4_resqx&autorun=1
  useEffect(() => {
    if (!data) return;
    const id = setTimeout(() => {
      const q = new URLSearchParams(window.location.search);
      const valid = (p: string | null, fallback: string) => (p && data.meta.policies.some((x) => x.id === p) ? p : fallback);
      const sc = q.get("scenario");
      const okSc = sc && data.meta.scenarios.some((s) => s.id === sc) ? sc : scenario;
      const sd = Number(q.get("seed"));
      const okSd = Number.isInteger(sd) && sd >= 1 && sd <= 10000 ? sd : seed;
      const pa = valid(q.get("a"), policyA);
      const pb = valid(q.get("b"), policyB);
      setScenario(okSc);
      setSeed(okSd);
      setPolicyA(pa);
      setPolicyB(pb);
      if (q.get("autorun") === "1") void start(okSc, okSd, pa, pb);
    }, 0);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  if (staticError) return <div className="error">{staticError}</div>;
  if (!data) return <div className="loading">Connecting to the RESQ-X API…</div>;
  const labels = sims ? [POLICY_LABEL[sims[0].policy], POLICY_LABEL[sims[1].policy]] : [];
  // Make the longer run drive the slider range.
  const longer = sims ? (sims[0].last_event >= sims[1].last_event ? sims[0] : sims[1]) : null;

  const policySelect = (value: string, set: (v: string) => void, label: string) => (
    <label>
      {label}
      <select value={value} onChange={(e) => set(e.target.value)}>
        {data.meta.policies.map((p) => (
          <option key={p.id} value={p.id}>
            {POLICY_LABEL[p.id] ?? p.id}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <div className="page">
      <div className="controls-row">
        <RunControls
          meta={data.meta}
          scenario={scenario}
          seed={seed}
          onScenario={setScenario}
          onSeed={setSeed}
          onRun={() => void start()}
          loading={loading}
          runLabel="Run both"
        />
        <div className="controls">
          {policySelect(policyA, setPolicyA, "Left")}
          {policySelect(policyB, setPolicyB, "Right")}
        </div>
      </div>
      {error && <div className="error">{error}</div>}
      {!sims && !loading && (
        <div className="panel">
          Pick two policies and press <b>Run both</b>. Both run on the same seed, so they face identical calls, traffic and
          hospital walk-ins. Default: P1 Nearest vs P4 RESQ-X under hospital overload.
        </div>
      )}
      {sims && longer && (
        <>
          <TimeControls sim={longer} {...play} />
          <p className="muted small">
            Same calls, same traffic luck and same walk-in hospital patients on both sides. Click a call on either map to compare
            the two decisions for it.
          </p>
          <div className="two-maps">
            {sims.map((s, i) => (
              <div key={i}>
                <div className="map-title">{labels[i]}</div>
                <SimMap sim={s} meta={data.meta} roads={data.roads} t={play.t} selectedCallId={selected} onSelectCall={setSelected} height={470} />
              </div>
            ))}
          </div>
          <Legend />
          <div className="two-cols">
            <LiveScoreboard sims={sims} t={play.t} labels={labels} />
            <FinalSummary sims={sims} labels={labels} />
          </div>
          {selected !== null && (
            <div className="two-cols">
              {sims.map((s, i) => (
                <div key={i}>
                  <div className="map-title">{labels[i]}</div>
                  <DecisionPanel sim={s} meta={data.meta} call={s.calls.find((c) => c.id === selected) ?? null} />
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
