"use client";

import { useEffect, useMemo, useState } from "react";

import CallList from "@/components/CallList";
import { Legend, RunControls, TimeControls } from "@/components/Controls";
import DecisionPanel from "@/components/DecisionPanel";
import SimMap from "@/components/MapClient";
import { FinalSummary, LiveScoreboard } from "@/components/Summary";
import { usePlayback, useSimulation, useStaticData } from "@/lib/hooks";
import { POLICY_LABEL } from "@/lib/sim";

export default function LivePage() {
  const { data, error: staticError } = useStaticData();
  const { sim, loading, error, run } = useSimulation();
  const [scenario, setScenario] = useState("S3_overload");
  const [seed, setSeed] = useState(1);
  const [policy, setPolicy] = useState("P4_resqx");
  const [selected, setSelected] = useState<number | null>(null);
  const play = usePlayback(sim?.last_event ?? 0);
  const { setT, setPlaying } = play;

  const start = async (sc = scenario, sd = seed, po = policy) => {
    setPlaying(false);
    setSelected(null);
    const r = await run(sc, sd, po);
    if (r) setT(0);
  };

  // Demo links: /?scenario=S3_overload&seed=1&policy=P4_resqx&autorun=1
  useEffect(() => {
    if (!data) return;
    const id = setTimeout(() => {
      const q = new URLSearchParams(window.location.search);
      const sc = q.get("scenario");
      const po = q.get("policy");
      const sd = Number(q.get("seed"));
      const okSc = sc && data.meta.scenarios.some((s) => s.id === sc) ? sc : scenario;
      const okPo = po && data.meta.policies.some((p) => p.id === po) ? po : policy;
      const okSd = Number.isInteger(sd) && sd >= 1 && sd <= 10000 ? sd : seed;
      setScenario(okSc);
      setPolicy(okPo);
      setSeed(okSd);
      if (q.get("autorun") === "1") void start(okSc, okSd, okPo);
    }, 0);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  const decisions = useMemo(
    () => (sim ? sim.calls.filter((c) => c.t_dispatch !== null).sort((a, b) => (a.t_dispatch as number) - (b.t_dispatch as number)) : []),
    [sim],
  );
  const jump = (dir: 1 | -1) => {
    if (!sim) return;
    const list = dir === 1 ? decisions : [...decisions].reverse();
    const next = list.find((c) => (dir === 1 ? (c.t_dispatch as number) > play.t + 1 : (c.t_dispatch as number) < play.t - 1));
    if (next) {
      setPlaying(false);
      setT(next.t_dispatch as number);
      setSelected(next.id);
    }
  };

  if (staticError) return <div className="error">{staticError}</div>;
  if (!data) return <div className="loading">Connecting to the RESQ-X API…</div>;
  const call = sim?.calls.find((c) => c.id === selected) ?? null;

  return (
    <div className="page">
      <RunControls
        meta={data.meta}
        scenario={scenario}
        seed={seed}
        policy={policy}
        onScenario={setScenario}
        onSeed={setSeed}
        onPolicy={setPolicy}
        onRun={() => void start()}
        loading={loading}
      />
      {error && <div className="error">{error}</div>}
      {!sim && !loading && (
        <div className="panel">
          Choose a scenario, seed and policy, then press <b>Run simulation</b>. The real RESQ-X engine runs on the server (a
          RESQ-X run takes a few seconds) and the shift is replayed here on the Bengaluru road map.
        </div>
      )}
      {sim && (
        <>
          <TimeControls
            sim={sim}
            {...play}
            onNextCall={() => jump(1)}
            onPrevCall={() => jump(-1)}
          />
          <div className="layout">
            <div className="main-col">
              <div className="map-title">
                {POLICY_LABEL[sim.policy]} · {sim.scenario.replace("_", " ")} · seed {sim.seed}
              </div>
              <SimMap
                sim={sim}
                meta={data.meta}
                roads={data.roads}
                t={play.t}
                selectedCallId={selected}
                onSelectCall={(id) => setSelected(id)}
              />
              <Legend />
              <CallList
                sim={sim}
                t={play.t}
                selectedId={selected}
                onSelect={(id, at) => {
                  setPlaying(false);
                  setSelected(id);
                  setT(at);
                }}
              />
            </div>
            <div className="side-col">
              <DecisionPanel sim={sim} meta={data.meta} call={call} />
              <LiveScoreboard sims={[sim]} t={play.t} labels={[POLICY_LABEL[sim.policy]]} />
              <FinalSummary sims={[sim]} labels={[POLICY_LABEL[sim.policy]]} />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
