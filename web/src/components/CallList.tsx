"use client";

import type { SimResult } from "@/lib/api";
import { callStateAt, fmt, SEV_LABEL } from "@/lib/sim";

interface Props {
  sim: SimResult;
  t: number;
  selectedId: number | null;
  onSelect: (id: number, jumpTo: number) => void;
}

export default function CallList({ sim, t, selectedId, onSelect }: Props) {
  return (
    <div className="panel call-list">
      <h3>Calls ({sim.calls.length})</h3>
      <div className="scroll">
        <table className="grid small">
          <thead>
            <tr>
              <th>#</th>
              <th>Time</th>
              <th>Severity</th>
              <th>Now</th>
              <th>Response</th>
              <th>Handover</th>
              <th title="Different from nearest">≠</th>
              <th title="Low confidence">!</th>
            </tr>
          </thead>
          <tbody>
            {sim.calls.map((c) => {
              const st = callStateAt(c, t);
              return (
                <tr
                  key={c.id}
                  className={`clickable ${c.id === selectedId ? "row-chosen" : ""} ${st === "future" ? "faded" : ""}`}
                  onClick={() => onSelect(c.id, c.t_dispatch ?? c.t_call)}
                  title="Show this decision"
                >
                  <td>{c.id}</td>
                  <td>{c.clock}</td>
                  <td>
                    <span className={`sev sev-${c.severity}`}>{SEV_LABEL[c.severity]}</span>
                  </td>
                  <td>{st === "future" ? "" : st}</td>
                  <td>{fmt(c.response_min)}</td>
                  <td>{fmt(c.to_handover_min)}</td>
                  <td>{c.differs_from_nearest ? "≠" : ""}</td>
                  <td>{c.rx_low_confidence ? "!" : ""}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
