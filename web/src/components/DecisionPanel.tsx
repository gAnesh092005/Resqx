"use client";

import type { Call, Meta, SimResult } from "@/lib/api";
import { fmt, SEV_LABEL } from "@/lib/sim";

interface Props {
  sim: SimResult;
  meta: Meta;
  call: Call | null;
}

const A = (i: number | null) => (i === null ? "–" : `A${i + 1}`);

export default function DecisionPanel({ sim, meta, call }: Props) {
  if (!call) {
    return (
      <div className="panel">
        <h3>Decision</h3>
        <p className="muted">Click a call on the map or in the list, or use “Next decision”, to see why it was dispatched the way it was.</p>
      </div>
    );
  }
  const H = (i: number | null) => (i === null ? "–" : meta.hospitals[i].id);
  const isRx = call.candidates !== null;
  const dispatched = call.t_dispatch !== null;
  return (
    <div className="panel">
      <h3>
        Call #{call.id} · {call.clock} · <span className={`sev sev-${call.severity}`}>{SEV_LABEL[call.severity]}</span>
      </h3>
      {!dispatched ? (
        <p className="warn">Not dispatched before the end of the simulation (no free ambulance).</p>
      ) : (
        <>
          <table className="kv">
            <tbody>
              <tr>
                <td>Chosen</td>
                <td>
                  <b>
                    {A(call.ambulance)} → {H(call.hospital)}
                  </b>{" "}
                  {call.hospital !== null && <span className="muted">({meta.hospitals[call.hospital].name})</span>}
                </td>
              </tr>
              <tr>
                <td>Nearest</td>
                <td>
                  {A(call.near_ambulance)} → {H(call.near_hospital)}{" "}
                  {call.differs_from_nearest ? <span className="tag tag-diff">different choice</span> : <span className="tag">same as nearest</span>}
                </td>
              </tr>
              <tr>
                <td>Waited for ambulance</td>
                <td>{fmt(call.wait_dispatch_min)} min</td>
              </tr>
              <tr>
                <td>Predicted drive to scene</td>
                <td>
                  {fmt(call.pred_scene_min)} min <span className="muted">(90% range {fmt(call.pred_scene_lo_min)}–{fmt(call.pred_scene_hi_min)})</span>
                </td>
              </tr>
              <tr>
                <td>Actual (simulated)</td>
                <td>
                  drive {fmt(call.true_scene_drive_min)} · response {fmt(call.response_min)} · hospital wait {fmt(call.hosp_wait_min)} · handover{" "}
                  <b>{fmt(call.to_handover_min)}</b> min
                </td>
              </tr>
              <tr>
                <td>Regret</td>
                <td>
                  {fmt(call.regret_min)} min{" "}
                  <span className="muted">
                    (best candidate pair in hindsight: {fmt(call.hindsight_best_T_min)} min; ignores effects on later calls)
                  </span>
                </td>
              </tr>
            </tbody>
          </table>

          {isRx && (
            <>
              {call.rx_low_confidence && (
                <p className="warn">
                  Low confidence — dispatcher should check.{" "}
                  {call.rx_close_call && `Runner-up within ${fmt(call.rx_gap_pct)}% of the best score. `}
                  {call.rx_uncertain && `Chosen option wins in only ${fmt((call.rx_win_prob ?? 0) * 100, 0)}% of futures.`}
                </p>
              )}
              <p className="explain">{call.explanation}</p>
              <h4>
                What-if rollouts: best {call.candidates?.length} pairs by score ({String(meta.resqx.N ?? 300)} futures each, β ={" "}
                {String(meta.resqx.beta ?? "")})
              </h4>
              <table className="grid">
                <thead>
                  <tr>
                    <th>Pair</th>
                    <th title="Expected time-to-handover">E[T]</th>
                    <th>P90</th>
                    <th title="Average of the worst 10% of futures">CVaR</th>
                    <th title="(1-β)·E + β·CVaR">Score</th>
                    <th title="Expected arrival at scene">To scene</th>
                    <th title="Expected wait for a hospital bay">Bay wait</th>
                  </tr>
                </thead>
                <tbody>
                  {call.candidates?.map((c, i) => {
                    const chosen = c.amb === call.ambulance && c.hosp === call.hospital;
                    const near = c.amb === call.near_ambulance && c.hosp === call.near_hospital;
                    return (
                      <tr key={`${c.amb}-${c.hosp}`} className={chosen ? "row-chosen" : near ? "row-near" : ""}>
                        <td>
                          {i + 1}. {A(c.amb)} → {H(c.hosp)} {chosen ? "✔" : near ? "(nearest)" : ""}
                        </td>
                        <td>{fmt(c.E)}</td>
                        <td>{fmt(c.P90)}</td>
                        <td>{fmt(c.CVaR)}</td>
                        <td>{fmt(c.score)}</td>
                        <td>{fmt(c.resp_E)}</td>
                        <td>{fmt(c.wait_E)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="muted small">All times in minutes from the call. Policy: {sim.policy_description}.</p>
            </>
          )}
          {!isRx && <p className="muted small">{sim.policy_description}. Switch to P4 RESQ-X to see the what-if rollouts.</p>}
        </>
      )}
    </div>
  );
}
