"""Simulation service used by the API: runs the real simulator and policies, returns JSON-ready data.

Nothing here re-implements the engine. Every response comes from src.sim.Simulation running
the real policy objects (P1 Nearest ... P5 Oracle) on the same seeded call streams that the
experiments use, so the dashboard shows the actual system.
"""
import json
import math
import re
import threading
from collections import OrderedDict

import numpy as np
import pandas as pd

from src.config import ROOT, apply_scenario, load_base, load_scenarios, path
from src.metrics.metrics import call_log, summarise
from src.models.predictor import TravelModel
from src.policies.myopic import MyopicETAPolicy
from src.policies.nearest import NearestPolicy
from src.policies.resqx import ExpectedOnlyPolicy, OraclePolicy, RESQXPolicy
from src.sim.call_generator import generate_calls
from src.sim.simulator import Simulation
from src.sim.world import load_world
from src.viz.tracks import Geo, Timeline, clock

POLICIES = {
    "P1_nearest": (NearestPolicy, "Nearest ambulance -> nearest hospital (common practice)"),
    "P2_myopic_eta": (MyopicETAPolicy, "Lowest ML-predicted ETA -> nearest hospital (same choices as P1)"),
    "P3_expected_only": (ExpectedOnlyPolicy, "RESQ-X rollouts, expected time only (beta = 0)"),
    "P4_resqx": (RESQXPolicy, "RESQ-X: hospital-aware, risk-aware Monte Carlo rollouts (proposed)"),
    "P5_oracle": (OraclePolicy, "Hindsight oracle: knows the future, upper bound only, not a real policy"),
}
DISCLAIMER = ("SIMULATION / research prototype. Not connected to real ambulances, hospitals or patients. "
              "Road network is real (OpenStreetMap, Bengaluru); ambulances, hospital load and patients are simulated.")
FIG_RE = re.compile(r"^[A-Za-z0-9_\-]+\.png$")


def clean(x):
    """Make numpy / pandas values JSON-safe (NaN and inf -> None)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


def r6(lat, lon):
    return [round(float(lon), 6), round(float(lat), 6)]


class SimService:
    def __init__(self, cache_size=24):
        self.base = load_base()
        self.scenarios = load_scenarios()
        self._lock = threading.Lock()
        self._world = None
        self._geo = None
        self._tm = {}
        self._cache = OrderedDict()
        self._cache_size = cache_size

    # ---------- lazy, shared resources ----------
    def world(self):
        if self._world is None:
            self._world = load_world(self.base)
        return self._world

    def geo(self):
        with self._lock:
            if self._geo is None:
                self._geo = Geo(self.base, self.world())
        return self._geo

    def travel_model(self, scenario, cfg):
        if scenario not in self._tm:
            self._tm[scenario] = TravelModel(cfg)
        return self._tm[scenario]

    # ---------- metadata ----------
    def meta(self):
        w = self.world()
        geo = self.geo()
        return clean({
            "disclaimer": DISCLAIMER,
            "attribution": "Map data (c) OpenStreetMap contributors (ODbL)",
            "center": {"lat": self.base["map"]["center_lat"], "lon": self.base["map"]["center_lon"]},
            "scenarios": [{"id": k, "description": (v or {}).get("description", "")} for k, v in self.scenarios.items()],
            "policies": [{"id": k, "description": d} for k, (_, d) in POLICIES.items()],
            "hospitals": [{"id": h["id"], "name": h["name"], "lat": geo.latlon(h["node"])[0], "lon": geo.latlon(h["node"])[1],
                           "bays": self.base["hospitals"]["bays"][i]} for i, h in enumerate(w.hospitals)],
            "bases": [{"id": b["id"], "name": b["name"], "synthetic": b["synthetic_location"],
                       "lat": geo.latlon(b["node"])[0], "lon": geo.latlon(b["node"])[1]} for b in w.bases],
            "fleet": self.base["fleet"]["n_ambulances"],
            "shift": {"start_hour": self.base["sim"]["start_hour"], "hours": self.base["sim"]["shift_hours"],
                      "drain_hours": self.base["sim"]["drain_hours"], "display_date": self.base["sim"]["display_date"]},
            "resqx": self.base.get("resqx", {}),
        })

    def roads(self):
        return self.geo().major_roads()

    # ---------- simulation ----------
    def simulate(self, scenario, seed, policy):
        if scenario not in self.scenarios:
            raise ValueError(f"unknown scenario {scenario}")
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")
        key = (scenario, int(seed), policy)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        geo = self.geo()
        cfg = apply_scenario(self.base, scenario)
        cfg["sim"]["travel_model"] = "learned"
        world = self.world()
        with self._lock:      # simulator objects are not shared, but the travel-model cache is
            tm = self.travel_model(scenario, cfg)
            calls = generate_calls(cfg, world, int(seed), self.base["fleet"]["n_ambulances"])
            sim = Simulation(cfg, world, calls, POLICIES[policy][0](), int(seed), travel_model=tm).run()
            df = call_log(sim)
            summary = summarise(sim, df)
        out = self._serialise(cfg, sim, df, summary, scenario, int(seed), policy, geo)
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return out

    def _serialise(self, cfg, sim, df, summary, scenario, seed, policy, geo):
        tl = Timeline(sim, df, geo)
        w = sim.world
        tracks = []
        for a in sim.ambulances:
            legs = [{"t0": t0, "t1": t1, "status": st, "call_id": cid,
                     "path": [r6(la, lo) for la, lo in coords], "frac": [round(float(f), 4) for f in frac]}
                    for t0, t1, st, coords, frac, cid in tl.legs[a.id]]
            blat, blon = geo.latlon(w.bases[a.base]["node"])
            tracks.append({"id": a.id, "label": f"A{a.id + 1}", "base": w.bases[a.base]["id"],
                           "home": r6(blat, blon), "legs": legs})

        hospitals = []
        for i, h in enumerate(sim.hospitals):
            ev = []
            for r in h.records:
                ev.append((r["arrive"], 0, 1))
                if r["start"] is not None:
                    ev.append((r["start"], 1, -1))
                    ev.append((r["release"], -1, 0))
            ev.sort(key=lambda e: e[0])
            t_list, busy_list, q_list = [0.0], [0], [0]
            busy = q = 0
            for t, db, dq in ev:
                busy += db; q += dq
                if t == t_list[-1]:
                    busy_list[-1], q_list[-1] = busy, q
                else:
                    t_list.append(t); busy_list.append(busy); q_list.append(q)
            hospitals.append({"id": w.hospitals[i]["id"], "name": w.hospitals[i]["name"], "bays": h.capacity,
                              "t": [round(t, 1) for t in t_list], "busy": busy_list, "queued": q_list})

        calls = []
        cols = ["t_call", "t_dispatch", "t_scene", "t_leave_scene", "t_hosp", "t_bay", "t_handover", "t_back",
                "response_min", "to_handover_min", "hosp_wait_min", "wait_dispatch_min", "regret_min",
                "hindsight_T_min", "hindsight_best_T_min", "pred_scene_min", "pred_scene_lo_min", "pred_scene_hi_min",
                "true_scene_drive_min", "rx_E_min", "rx_P90_min", "rx_CVaR_min", "rx_nearest_E_min",
                "rx_nearest_CVaR_min", "rx_gap_pct", "rx_win_prob"]
        for _, r in df.iterrows():
            lat, lon = geo.latlon(geo.osm(int(r.node)))
            c = {"id": int(r.call_id), "severity": r.severity, "pos": r6(lat, lon),
                 "clock": clock(cfg, r.t_call).strftime("%H:%M")}
            for k in cols:
                c[k] = r.get(k, np.nan)
            for k in ("ambulance", "hospital", "near_ambulance", "near_hospital", "base", "near_base"):
                v = r.get(k, np.nan)
                c[k] = None if pd.isna(v) else int(v)
            for k in ("differs_from_nearest", "rx_low_confidence", "rx_close_call", "rx_uncertain"):
                v = r.get(k, np.nan)
                c[k] = None if pd.isna(v) else bool(v)
            exp = r.get("rx_explanation", np.nan)
            c["explanation"] = None if pd.isna(exp) else str(exp)
            cand = r.get("rx_candidates", np.nan)
            c["candidates"] = json.loads(cand) if isinstance(cand, str) else None
            # Nearest alternative route, only when the policy chose something else.
            if c["differs_from_nearest"] and c["near_base"] is not None:
                scene = geo.osm(int(r.node))
                nb, nh = w.bases[c["near_base"]]["node"], w.hospitals[c["near_hospital"]]["node"]
                c["near_route"] = {"to_scene": [r6(*geo.latlon(n)) for n in geo.route_from(nb, scene)],
                                   "to_hospital": [r6(*geo.latlon(n)) for n in geo.route_to_hosp(scene, nh)]}
            calls.append(c)

        return clean({
            "scenario": scenario, "seed": seed, "policy": policy, "policy_description": POLICIES[policy][1],
            "horizon": sim.horizon, "shift_end": cfg["sim"]["shift_hours"] * 3600, "last_event": tl.last_event,
            "start": clock(cfg, 0).isoformat(), "summary": summary,
            "tracks": tracks, "hospitals": hospitals, "calls": calls,
        })

    # ---------- saved experiment results ----------
    def results(self):
        tables = path(self.base, "results_dir") / "tables"

        def table(name):
            f = tables / name
            return clean(pd.read_csv(f).to_dict(orient="records")) if f.exists() else None

        model = tables / "stage2_model_metrics.json"
        figs = path(self.base, "results_dir") / "figures"
        return {
            "stage3_summary": table("stage3_summary.csv"),
            "stage3_paired": table("stage3_paired.csv"),
            "beta_sweep": table("stage3_beta_sweep.csv"),
            "flag_tuning": table("stage3_flag_tuning.csv"),
            "model_metrics": table("stage2_model_metrics.csv"),
            "coverage_by_group": table("stage2_coverage_by_group.csv"),
            "model_split": json.loads(model.read_text(encoding="utf-8"))["split"] if model.exists() else None,
            "figures": sorted(p.name for p in figs.glob("*.png")),
        }

    def figure_path(self, name):
        if not FIG_RE.match(name):
            return None
        p = (path(self.base, "results_dir") / "figures" / name).resolve()
        figs = (ROOT / "results" / "figures").resolve()
        return p if p.parent == figs and p.exists() else None
