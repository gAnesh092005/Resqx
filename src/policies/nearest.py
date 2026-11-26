"""P1 baseline: nearest free ambulance (free-flow road time) -> nearest hospital to the scene."""
import numpy as np

from src.policies.base import Policy


class NearestPolicy(Policy):
    name = "P1_nearest"

    def choose(self, call, free_ambulances, state):
        w = state.world
        amb = min(free_ambulances, key=lambda a: w.base_to_node[a.base, call.node])
        h = int(np.argmin(w.node_to_hosp[:, call.node]))
        c = state.congestion()
        info = {
            "est_to_scene_min": w.base_to_node[amb.base, call.node] * c / 60,
            "est_to_hosp_min": w.node_to_hosp[h, call.node] * c / 60,
        }
        return amb, h, info
