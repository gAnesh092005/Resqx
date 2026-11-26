"""P2 baseline: ambulance with the lowest ML-predicted ETA -> nearest hospital.

ETA = free-flow road time x Bengaluru congestion(hour) x predicted travel factor
(M1_transfer: hour, day, severity, system load). Also reports the 90% interval.

Note: the predicted factor depends on the call and the time, not on which ambulance goes,
so the ranking of ambulances is the same as P1 Nearest. P2 therefore makes the same
choices as P1; what it adds is a calibrated ETA range for each choice. The value of the
ML model is used in Stage 3, where the range feeds the risk-aware rollouts.
"""
import numpy as np

from src.policies.base import Policy


class MyopicETAPolicy(Policy):
    name = "P2_myopic_eta"

    def choose(self, call, free_ambulances, state):
        w, tm = state.world, state.travel_model
        c = state.congestion()
        pf, lo, hi = tm.predict(state.clock_hour(), call.sev_level, state.load_ratio())
        eta = {a.id: w.base_to_node[a.base, call.node] * c * pf for a in free_ambulances}
        amb = min(free_ambulances, key=lambda a: eta[a.id])
        h = int(np.argmin(w.node_to_hosp[:, call.node]))
        ff = w.base_to_node[amb.base, call.node] * c
        info = {
            "est_to_scene_min": eta[amb.id] / 60,
            "est_to_scene_lo_min": ff * lo / 60,
            "est_to_scene_hi_min": ff * hi / 60,
            "est_to_hosp_min": w.node_to_hosp[h, call.node] * c * pf / 60,
        }
        return amb, h, info
