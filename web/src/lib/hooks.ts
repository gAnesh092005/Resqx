"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api, type Meta, type RoadsGeoJSON, type SimResult } from "./api";

// Meta and roads never change while the app is open: fetch once and share.
let staticPromise: Promise<{ meta: Meta; roads: RoadsGeoJSON }> | null = null;

export function useStaticData() {
  const [data, setData] = useState<{ meta: Meta; roads: RoadsGeoJSON } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!staticPromise) {
      staticPromise = Promise.all([api.meta(), api.roads()]).then(([meta, roads]) => ({ meta, roads }));
      staticPromise.catch(() => {
        staticPromise = null; // allow a retry on the next mount
      });
    }
    let alive = true;
    staticPromise.then((d) => alive && setData(d)).catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, []);
  return { data, error };
}

export function useSimulation() {
  const [sim, setSim] = useState<SimResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reqId = useRef(0);
  const run = useCallback(async (scenario: string, seed: number, policy: string) => {
    const id = ++reqId.current;
    setLoading(true);
    setError(null);
    try {
      const r = await api.simulate(scenario, seed, policy);
      if (id === reqId.current) setSim(r);
      return r;
    } catch (e) {
      if (id === reqId.current) setError((e as Error).message);
      return null;
    } finally {
      if (id === reqId.current) setLoading(false);
    }
  }, []);
  return { sim, loading, error, run };
}

/** Simulated clock with play/pause. speed = simulated minutes per real second. */
export function usePlayback(end: number) {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const last = useRef<number | null>(null);

  useEffect(() => {
    if (!playing) {
      last.current = null;
      return;
    }
    let frame = 0;
    const step = (now: number) => {
      if (last.current !== null) {
        const dt = (now - last.current) / 1000;
        setT((prev) => {
          const next = prev + dt * speed * 60;
          if (next >= end) {
            setPlaying(false);
            return end;
          }
          return next;
        });
      }
      last.current = now;
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing, speed, end]);

  return { t, setT, playing, setPlaying, speed, setSpeed };
}
