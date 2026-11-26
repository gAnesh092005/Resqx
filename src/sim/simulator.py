"""SimPy discrete-event simulation of one shift.

Flow per call:  arrive -> (wait if no ambulance free) -> dispatch -> drive to scene ->
on scene -> drive to hospital -> wait for a free bay (offload delay) -> handover ->
drive back to base -> free again.

Simplification: an ambulance becomes free only when it is back at its base (no
re-dispatch while returning). Clock unit: seconds from shift start.

Hindsight (regret and oracle): at every decision the simulator also computes, for each
candidate (ambulance, hospital) pair, the time-to-handover that pair WOULD have had, using
the call's true pre-drawn travel luck, scene time and the hospital's true queue and future
background patients. Only effects of LATER dispatches are ignored (plan 11.4 note).
"""
import heapq
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np
import simpy

from src.models.predictor import TravelModel
from src.policies.base import StateView
from src.sim.call_generator import PRIORITY, expected_rate
from src.sim.hospital import Hospital


@dataclass
class Ambulance:
    id: int
    base: int                 # base index (its home)
    status: str = "idle"


class Simulation:
    def __init__(self, cfg, world, calls, policy, seed, travel_model=None):
        self.cfg, self.world, self.calls, self.policy, self.seed = cfg, world, calls, policy, seed
        s = cfg["sim"]
        self.horizon = (s["shift_hours"] + s["drain_hours"]) * 3600
        self.env = simpy.Environment()
        self.hospitals = [Hospital(self.env, i, cfg, seed, self.horizon) for i in range(len(world.hospitals))]
        n_amb = cfg["fleet"]["n_ambulances"]
        self.ambulances = [Ambulance(id=i, base=i % len(world.bases)) for i in range(n_amb)]
        self.call_times = [c.t for c in calls]          # sorted (generated in time order)
        self.waiting = []          # heap of (priority, t, call_id)
        self.in_flight = {}        # call_id -> call, from dispatch until arrival at hospital
        self.travel = travel_model if travel_model is not None else TravelModel(cfg)
        self.state = StateView(self)
        self.samples = []
        self.decision_ms = []
        self._hindsight = None
        rc = cfg.get("resqx", {})
        self.k_candidates = rc.get("K", 5)

    # ---------- helpers ----------
    def clock_hour(self, t):
        return int((self.cfg["sim"]["start_hour"] + t / 3600) % 24)

    def congestion(self, t):
        return self.cfg["congestion_by_hour"][self.clock_hour(t)]

    def load_ratio(self, t):
        """Calls in the previous 60 min / usual calls per hour (same definition as the NYC feature).

        Exact for any t because call times are pre-generated; policies only get t = now.
        """
        recent = bisect_left(self.call_times, t) - bisect_right(self.call_times, t - 3600)
        return recent / max(0.5, expected_rate(self.cfg, self.world, t, with_surge=False))

    def trip_time(self, free_flow_s, u, call, t, sev_level=None):
        """True travel time of one trip starting at time t.

        Assumption: the scene-travel model (trained on NYC dispatch-to-scene trips) is also used
        for the scene->hospital and hospital->base legs; NYC has no comparable per-leg model.
        """
        sev = call.sev_level if sev_level is None else sev_level
        f = self.travel.true_factor(u, self.clock_hour(t), sev, self.load_ratio(t))
        return free_flow_s * self.congestion(t) * f

    def free_ambulances(self):
        return [a for a in self.ambulances if a.status == "idle"]

    # ---------- hindsight ----------
    def true_hosp_arrival(self, call, amb, h, now):
        """True arrival time at hospital h if amb is sent now (same formula serve() uses)."""
        w = self.world
        t1 = self.trip_time(w.base_to_node[amb.base, call.node], call.u_scene[amb.id], call, now)
        t_leave = now + t1 + call.scene_s
        return t_leave + self.trip_time(w.node_to_hosp[h, call.node], call.u_hosp[h], call, t_leave)

    def true_wait(self, h, arrive, now, exclude=None):
        """Offload wait at hospital h for a patient arriving at `arrive`, replaying the true queue.

        Includes: patients in bays now, patients queued now, pre-drawn background arrivals,
        and our ambulances already heading to h. Excludes dispatches made after `now`.
        """
        hosp = self.hospitals[h]
        free = [r["release"] for r in hosp.occupants(now)]
        free += [now] * (hosp.capacity - len(free))
        items = [(r["arrive"], r["service"]) for r in hosp.queued(now)]
        items += [(a, s) for a, s in hosp.background if now < a < arrive]
        for c in self.in_flight.values():
            if c.id != exclude and c.log["hospital"] == h and now < c.plan_hosp_arrival < arrive:
                items.append((c.plan_hosp_arrival, hosp.our_service_s(c.bay_z)))
        items.sort()
        heapq.heapify(free)
        for a, svc in items:
            f = heapq.heappop(free)
            heapq.heappush(free, max(a, f) + svc)
        return max(0.0, heapq.heappop(free) - arrive)

    def hindsight(self, call, free, now):
        """True time-to-handover (minutes from the call) for the K nearest ambulances x all hospitals."""
        w = self.world
        cands = sorted(free, key=lambda a: w.base_to_node[a.base, call.node])[: self.k_candidates]
        out = {}
        for amb in cands:
            for h in range(len(self.hospitals)):
                arr = self.true_hosp_arrival(call, amb, h, now)
                wait = self.true_wait(h, arr, now)
                out[(amb.id, h)] = (arr + wait + self.hospitals[h].handover_s - call.t) / 60
        return out

    # ---------- processes ----------
    def call_source(self):
        for call in self.calls:
            yield self.env.timeout(max(0.0, call.t - self.env.now))
            call.log["t_call"] = self.env.now
            call.log["load_ratio_at_call"] = self.load_ratio(self.env.now)
            heapq.heappush(self.waiting, (PRIORITY[call.severity], call.t, call.id))
            self.try_dispatch()

    def try_dispatch(self):
        w = self.world
        while self.waiting:
            free = self.free_ambulances()
            if not free:
                return
            _, _, cid = heapq.heappop(self.waiting)
            call = self.calls[cid]
            now = self.env.now
            self._hindsight = self.hindsight(call, free, now)
            t0 = time.perf_counter()
            amb, h, info = self.policy.choose(call, free, self.state)
            self.decision_ms.append((time.perf_counter() - t0) * 1000)
            truth = self._hindsight
            self._hindsight = None
            if (amb.id, h) not in truth:       # chosen outside the K nearest
                arr = self.true_hosp_arrival(call, amb, h, now)
                truth[(amb.id, h)] = (arr + self.true_wait(h, arr, now) + self.hospitals[h].handover_s - call.t) / 60
            best = min(truth.values())
            near_amb = min(free, key=lambda a: w.base_to_node[a.base, call.node])
            near_h = int(np.argmin(w.node_to_hosp[:, call.node]))
            amb.status = "busy"
            # Model forecast for the chosen scene trip (logged for every policy, used for coverage).
            ff = w.base_to_node[amb.base, call.node] * self.congestion(now)
            pf, lo, hi = self.travel.predict(self.clock_hour(now), call.sev_level, self.load_ratio(now))
            call.plan_hosp_arrival = self.true_hosp_arrival(call, amb, h, now)
            scene_med = np.exp(self.world.stats["scene_time_by_level"][call.severity]["log_mean"]) * 60
            call.est_hosp_arrival = now + ff * pf + scene_med + w.node_to_hosp[h, call.node] * self.congestion(now) * pf
            call.log.update(
                t_dispatch=now, ambulance=amb.id, base=amb.base, hospital=h,
                near_ambulance=near_amb.id, near_base=near_amb.base, near_hospital=near_h,
                differs_from_nearest=bool(near_amb.id != amb.id or near_h != h),
                pred_scene_min=ff * pf / 60, pred_scene_lo_min=ff * lo / 60, pred_scene_hi_min=ff * hi / 60,
                hindsight_T_min=truth[(amb.id, h)], hindsight_best_T_min=best,
                regret_min=truth[(amb.id, h)] - best, n_candidates=len(truth), **info)
            self.in_flight[call.id] = call
            self.env.process(self.serve(call, amb, h))

    def serve(self, call, amb, h):
        w, env, hosp = self.world, self.env, self.hospitals[h]
        drive = self.trip_time(w.base_to_node[amb.base, call.node], call.u_scene[amb.id], call, env.now)
        call.log["true_scene_drive_min"] = drive / 60
        yield env.timeout(drive)
        call.log["t_scene"] = env.now
        yield env.timeout(call.scene_s)
        call.log["t_leave_scene"] = env.now
        drive = self.trip_time(w.node_to_hosp[h, call.node], call.u_hosp[h], call, env.now)
        yield env.timeout(drive)
        call.log["t_hosp"] = env.now
        self.in_flight.pop(call.id, None)
        rec = {"kind": "ours", "arrive": env.now, "service": hosp.our_service_s(call.bay_z), "start": None, "release": None}
        hosp.records.append(rec)
        req = hosp.res.request()
        yield req                                    # offload delay: wait for a free bay
        rec["start"], rec["release"] = env.now, env.now + rec["service"]
        call.log["t_bay"] = env.now
        yield env.timeout(hosp.handover_s)
        call.log["t_handover"] = env.now
        env.process(self.hold_bay(hosp, req, rec["service"] - hosp.handover_s))
        # Return trip is driven without sirens: use the non-urgent travel pattern.
        drive = self.trip_time(w.hosp_to_node[h, w.base_node_idx[amb.base]], call.u_return, call, env.now,
                               sev_level=PRIORITY["non_urgent"])
        yield env.timeout(drive)
        call.log["t_back"] = env.now
        amb.status = "idle"
        self.try_dispatch()

    def hold_bay(self, hosp, req, remaining_s):
        yield self.env.timeout(max(0.0, remaining_s))
        hosp.res.release(req)

    def background_load(self, hosp):
        """Pre-drawn walk-in and other-service patients that compete for bays (synthetic)."""
        for arrive, service in hosp.background:
            yield self.env.timeout(max(0.0, arrive - self.env.now))
            self.env.process(self.bg_patient(hosp, arrive, service))

    def bg_patient(self, hosp, arrive, service):
        rec = {"kind": "background", "arrive": arrive, "service": service, "start": None, "release": None}
        hosp.records.append(rec)
        with hosp.res.request() as req:
            yield req
            rec["start"], rec["release"] = self.env.now, self.env.now + service
            yield self.env.timeout(service)

    def sampler(self):
        s = self.cfg["sim"]
        w = self.world
        rng = np.random.default_rng([self.seed, 99])
        demand_nodes = rng.choice(w.n_nodes, size=min(2000, w.n_nodes), replace=False)
        limit = s["coverage_threshold_min"] * 60
        while True:
            idle_bases = sorted({a.base for a in self.free_ambulances()})
            if idle_bases:
                best = w.base_to_node[idle_bases][:, demand_nodes].min(axis=0) * self.congestion(self.env.now)
                cov = float((best <= limit).mean())
            else:
                cov = 0.0
            self.samples.append({
                "t": self.env.now, "coverage": cov, "idle": len(self.free_ambulances()),
                "waiting_calls": len(self.waiting),
                **{f"H{i + 1}_occ": (h.res.count / h.capacity) for i, h in enumerate(self.hospitals)},
                **{f"H{i + 1}_queue": len(h.res.queue) for i, h in enumerate(self.hospitals)},
            })
            yield self.env.timeout(s["coverage_sample_min"] * 60)

    # ---------- run ----------
    def run(self):
        self.env.process(self.call_source())
        for hosp in self.hospitals:
            self.env.process(self.background_load(hosp))
        self.env.process(self.sampler())
        self.env.run(until=self.horizon)
        return self
