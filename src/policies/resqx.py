"""RESQ-X decision engine (plan section 11) and the expected-only variant (P3).

For each call:
  1. Candidates: the K nearest free ambulances (free-flow time) x every hospital.
  2. For each pair, N Monte Carlo futures of time-to-handover T (minutes from the call):
       T = time already waited + travel to scene + scene time + travel to hospital
           + offload wait at the hospital + handover.
     Travel: free-flow road time x Bengaluru congestion x factor sampled from the ML model's
     belief (point prediction + calibration residuals). Scene time: NYC-based lognormal for the
     call's severity. Hospital wait: forward simulation of that hospital's queue from what a
     dispatcher can see now (busy bays, queue, our ambulances already heading there) plus
     sampled walk-in arrivals and bay times.
     The same random draws are reused across pairs (common random numbers), so differences
     between pairs are not just noise.
  3. Score = (1 - beta) * E[T] + beta * CVaR_alpha(T), CVaR = mean of the worst (1-alpha) share.
  4. Pick the lowest score. Flag low confidence; build an explanation against the nearest pair.

The policy never reads the true future (see policies/base.py).
"""
import heapq
import json

import numpy as np

from src.policies.base import Policy
from src.sim.hospital import lognormal_mean, residual_life


def cvar(x, alpha):
    q = np.quantile(x, alpha)
    return float(x[x >= q].mean())


class RESQXPolicy(Policy):
    name = "P4_resqx"
    beta = None            # None -> read from config

    def __init__(self):
        self.params = None

    def _p(self, state):
        if self.params is None:
            rc = state.cfg.get("resqx", {})
            self.params = {"N": rc.get("N", 300), "K": rc.get("K", 5), "alpha": rc.get("alpha", 0.9),
                           "beta": rc.get("beta", 0.5) if self.beta is None else self.beta,
                           "close_call": rc.get("close_call_pct", 5) / 100,
                           "min_win_prob": rc.get("min_win_prob", 0.6),
                           "flag_rule": rc.get("flag_rule", "or"),
                           "horizon_s": rc.get("hospital_lookahead_min", 240) * 60}
        return self.params

    # ---------- hospital wait sampling ----------
    @staticmethod
    def _wait_samples(state, h, status, arrivals, rng):
        """Offload wait (s) at hospital h. arrivals: array (K, N) of arrival times for K ambulances.

        For each sample i, one queue future is drawn (remaining bay times of current patients,
        queued patients, our inbound ambulances, walk-ins) and replayed first-come-first-served.
        Waits for all K candidate arrival times are read off the same future.
        """
        # What the dispatcher BELIEVES about walk-in rates and bay times. Normally the same numbers
        # as the simulated hospitals; the sensitivity test makes the truth differ (hospitals_belief).
        hc = state.cfg.get("hospitals_belief") or state.cfg["hospitals"]
        mean_s, sig = hc["bay_time_mean_min"][h] * 60, hc["bay_time_sigma"]
        handover = hc["handover_min"] * 60
        rate = hc["background_per_hour"][h] / 3600
        now, cap = state.now, status["bays"]
        K, N = arrivals.shape
        waits = np.empty((K, N))
        rem = residual_life(rng, mean_s, sig, (N, status["busy"]))     # unknown remaining bay times
        q_svc = lognormal_mean(rng, mean_s, sig, (N, status["queued"]))
        inbound = status["inbound_est"]
        in_svc = np.maximum(lognormal_mean(rng, mean_s, sig, (N, len(inbound))), handover)
        horizon = max(float(arrivals.max()) - now, 0.0)
        n_bg = rng.poisson(rate * horizon, N) if rate > 0 else np.zeros(N, int)
        for i in range(N):
            free = list(now + rem[i]) + [now] * (cap - status["busy"])
            heapq.heapify(free)
            items = [(now, s) for s in q_svc[i]] + list(zip(inbound, in_svc[i]))
            if n_bg[i]:
                items += list(zip(now + rng.random(n_bg[i]) * horizon, lognormal_mean(rng, mean_s, sig, n_bg[i])))
            items.sort()
            order = np.argsort(arrivals[:, i])
            j = 0
            for k in order:
                a_k = arrivals[k, i]
                while j < len(items) and items[j][0] < a_k:
                    a, s = items[j]
                    f = heapq.heappop(free)
                    heapq.heappush(free, max(a, f) + s)
                    j += 1
                waits[k, i] = max(0.0, free[0] - a_k)
        return waits

    # ---------- decision ----------
    def choose(self, call, free_ambulances, state):
        p = self._p(state)
        N, K, alpha, beta = p["N"], p["K"], p["alpha"], p["beta"]
        w, tm, now = state.world, state.travel_model, state.now
        rng = np.random.default_rng([state.seed, 500, call.id])
        hour, load = state.clock_hour(), state.load_ratio()
        sev = call.sev_level
        handover = state.cfg["hospitals"]["handover_min"] * 60

        cands = sorted(free_ambulances, key=lambda a: w.base_to_node[a.base, call.node])[:K]
        n_h = len(w.hospitals)
        status = state.hospital_status()

        # Shared random draws (common random numbers across pairs).
        f1 = tm.factors_from_u(rng.random(N), hour, sev, load)
        st = w.stats["scene_time_by_level"][call.severity]
        scene = np.minimum(np.exp(rng.normal(st["log_mean"], st["log_std"], N)),
                           state.cfg["sim"]["scene_time_cap_min"]) * 60
        u2 = rng.random(N)
        waited = now - call.t

        ff1 = np.array([w.base_to_node[a.base, call.node] for a in cands])
        t1 = ff1[:, None] * state.congestion() * f1[None, :]                  # (K, N)
        t_leave = now + t1 + scene[None, :]
        t_mid = float(np.median(t_leave))                                       # typical leave time
        f2 = tm.factors_from_u(u2, state.clock_hour(t_mid), sev, load)
        results = []
        for h in range(n_h):
            t2 = w.node_to_hosp[h, call.node] * state.congestion(t_mid) * f2[None, :]
            arrive = t_leave + t2
            hrng = np.random.default_rng([state.seed, 600 + h, call.id])
            wait = self._wait_samples(state, h, status[h], arrive, hrng)
            T = (waited + t1 + scene[None, :] + t2 + wait + handover) / 60
            for k, amb in enumerate(cands):
                Tk = T[k]
                ET, CV = float(Tk.mean()), cvar(Tk, alpha)
                results.append({"amb": amb, "h": h, "E": ET, "P90": float(np.quantile(Tk, 0.9)), "CVaR": CV,
                                "score": (1 - beta) * ET + beta * CV, "T": Tk,
                                "resp_E": float((waited + t1[k]).mean() / 60), "wait_E": float(wait[k].mean() / 60)})

        results.sort(key=lambda r: r["score"])
        best = results[0]
        near_amb = cands[0]
        near_h = int(np.argmin(w.node_to_hosp[:, call.node]))
        near = next(r for r in results if r["amb"].id == near_amb.id and r["h"] == near_h)

        # Confidence. Same random draws are shared across pairs, so futures can be compared one by one.
        #   gap_pct:  how much better the best score is than the runner-up.
        #   win_prob: share of futures in which the chosen pair beats the runner-up (ties count half).
        second = results[1] if len(results) > 1 else best
        gap_pct = 100 * (second["score"] - best["score"]) / best["score"]
        win_prob = float(np.mean((best["T"] < second["T"]) + 0.5 * (best["T"] == second["T"]))) if second is not best else 1.0
        pf, lo, hi = tm.predict(hour, sev, load)
        close = gap_pct < p["close_call"] * 100
        uncertain = win_prob < p["min_win_prob"]
        info = {
            "rx_E_min": best["E"], "rx_P90_min": best["P90"], "rx_CVaR_min": best["CVaR"], "rx_score": best["score"],
            "rx_nearest_E_min": near["E"], "rx_nearest_CVaR_min": near["CVaR"], "rx_nearest_score": near["score"],
            "rx_gap_pct": gap_pct, "rx_win_prob": win_prob, "rx_interval_ratio": (hi - lo) / pf,
            "rx_close_call": bool(close), "rx_uncertain": bool(uncertain),
            "rx_low_confidence": bool(close and uncertain) if p["flag_rule"] == "and" else bool(close or uncertain),
            "rx_pairs": len(results),
            "rx_candidates": json.dumps([{"amb": r["amb"].id, "hosp": r["h"], "E": round(r["E"], 1), "P90": round(r["P90"], 1),
                                          "CVaR": round(r["CVaR"], 1), "score": round(r["score"], 1),
                                          "resp_E": round(r["resp_E"], 1), "wait_E": round(r["wait_E"], 1)}
                                         for r in results[:10]]),
            "rx_explanation": self.explain(best, near, status, w),
        }
        return best["amb"], best["h"], info

    @staticmethod
    def explain(best, near, status, w):
        hb, hn = w.hospitals[best["h"]]["id"], w.hospitals[near["h"]]["id"]
        if best is near:
            return f"Chose nearest: A{best['amb'].id + 1} -> {hb}. Expected handover {best['E']:.1f} min, worst-10% {best['CVaR']:.1f} min."
        sn = status[near["h"]]
        load = f"{sn['busy']}/{sn['bays']} bays busy, {sn['queued']} queued, {len(sn['inbound_est'])} inbound"
        return (f"Chose A{best['amb'].id + 1} -> {hb} instead of nearest A{near['amb'].id + 1} -> {hn}. "
                f"Arrival at scene {best['resp_E'] - near['resp_E']:+.1f} min vs nearest; "
                f"expected hospital wait {best['wait_E']:.1f} vs {near['wait_E']:.1f} min ({hn}: {load}). "
                f"Expected handover {best['E']:.1f} vs {near['E']:.1f} min; worst-10% {best['CVaR']:.1f} vs {near['CVaR']:.1f} min.")


class ExpectedOnlyPolicy(RESQXPolicy):
    """P3: same rollouts, beta = 0 (no risk term)."""
    name = "P3_expected_only"
    beta = 0.0


class OraclePolicy(Policy):
    """P5: hindsight oracle. Knows the true outcome of each candidate pair for THIS call.

    Upper bound for per-call choices only; not a real policy (it sees the future).
    """
    name = "P5_oracle"

    def choose(self, call, free_ambulances, state):
        truth = state.oracle_truth()
        by_id = {a.id: a for a in free_ambulances}
        (aid, h), T = min(truth.items(), key=lambda kv: kv[1])
        return by_id[aid], h, {"oracle_T_min": T}

