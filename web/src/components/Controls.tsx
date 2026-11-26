"use client";

import type { Meta, SimResult } from "@/lib/api";
import { clockAt, POLICY_LABEL } from "@/lib/sim";

interface RunControlsProps {
  meta: Meta;
  scenario: string;
  seed: number;
  policy?: string;
  onScenario: (s: string) => void;
  onSeed: (s: number) => void;
  onPolicy?: (p: string) => void;
  onRun: () => void;
  loading: boolean;
  runLabel?: string;
}

export function RunControls(p: RunControlsProps) {
  const desc = p.meta.scenarios.find((s) => s.id === p.scenario)?.description;
  return (
    <div className="controls">
      <label>
        Scenario
        <select value={p.scenario} onChange={(e) => p.onScenario(e.target.value)}>
          {p.meta.scenarios.map((s) => (
            <option key={s.id} value={s.id}>
              {s.id.replace("_", " ")}
            </option>
          ))}
        </select>
      </label>
      <label>
        Seed
        <input
          type="number"
          min={1}
          max={10000}
          value={p.seed}
          onChange={(e) => p.onSeed(Math.min(10000, Math.max(1, Number(e.target.value) || 1)))}
        />
      </label>
      {p.policy !== undefined && p.onPolicy && (
        <label>
          Policy
          <select value={p.policy} onChange={(e) => p.onPolicy?.(e.target.value)}>
            {p.meta.policies.map((x) => (
              <option key={x.id} value={x.id} title={x.description}>
                {POLICY_LABEL[x.id] ?? x.id}
              </option>
            ))}
          </select>
        </label>
      )}
      <button className="primary" onClick={p.onRun} disabled={p.loading}>
        {p.loading ? "Running simulation…" : (p.runLabel ?? "Run simulation")}
      </button>
      {desc && <span className="muted small">{desc}</span>}
    </div>
  );
}

interface TimeControlsProps {
  sim: SimResult;
  t: number;
  setT: (t: number) => void;
  playing: boolean;
  setPlaying: (p: boolean) => void;
  speed: number;
  setSpeed: (s: number) => void;
  onNextCall?: () => void;
  onPrevCall?: () => void;
}

export function TimeControls(p: TimeControlsProps) {
  const end = p.sim.last_event;
  const shiftPct = (p.sim.shift_end / end) * 100;
  return (
    <div className="time-controls">
      <button onClick={() => p.setPlaying(!p.playing)} className="primary" aria-label={p.playing ? "Pause" : "Play"}>
        {p.playing ? "❚❚ Pause" : "▶ Play"}
      </button>
      {p.onPrevCall && <button onClick={p.onPrevCall}>◀ Prev decision</button>}
      {p.onNextCall && <button onClick={p.onNextCall}>Next decision ▶</button>}
      <div className="clock" title="Simulated time">
        {clockAt(p.sim, p.t)}
      </div>
      <div className="slider-wrap">
        <input
          type="range"
          min={0}
          max={end}
          step={10}
          value={p.t}
          onChange={(e) => {
            p.setPlaying(false);
            p.setT(Number(e.target.value));
          }}
          aria-label="Simulated time"
        />
        <div className="shift-marker" style={{ left: `${shiftPct}%` }} title="End of shift: no new calls after this" />
      </div>
      <label className="small">
        Speed
        <select value={p.speed} onChange={(e) => p.setSpeed(Number(e.target.value))}>
          {[1, 2, 5, 10, 20].map((s) => (
            <option key={s} value={s}>
              {s} min/s
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}

export function Legend() {
  const item = (c: string, label: string, ring = false) => (
    <span className="legend-item">
      <span className="dot" style={{ background: c, outline: ring ? "2px solid #000" : undefined }} />
      {label}
    </span>
  );
  return (
    <div className="legend small">
      <b>Ambulances:</b>
      {item("#2e7d32", "idle")}
      {item("#d32f2f", "to scene")}
      {item("#f57c00", "on scene")}
      {item("#7b1fa2", "to hospital")}
      {item("#1565c0", "at hospital")}
      {item("#757575", "returning")}
      <b>Hospitals:</b>
      {item("#2e7d32", "< 70% bays")}
      {item("#ef6c00", "70–90%")}
      {item("#c62828", "full / queue")}
      <b>Calls:</b>
      {item("#b71c1c", "critical")}
      {item("#ef6c00", "urgent")}
      {item("#f9a825", "non-urgent")}
      {item("#bbb", "black ring = waiting", true)}
      <b>Selected call:</b>
      <span className="legend-item">
        <span className="bar" style={{ background: "#d32f2f" }} />
        chosen route
      </span>
      <span className="legend-item">
        <span className="bar" style={{ background: "#616161" }} />
        nearest alternative
      </span>
    </div>
  );
}
