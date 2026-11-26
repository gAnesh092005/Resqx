"""Dispatch policy interface.

A policy receives the call, the list of free ambulances and a read-only view of the
simulator state, and returns (ambulance, hospital_index, info). It must NOT read the
call's true noise values (u_scene, u_hosp, u_return, bay_z) or the hospitals' pre-drawn
future patients: those are the unknown future. Only the hindsight oracle (P5) may call
StateView.oracle_truth(), and it is reported as an upper bound, not a real policy.
"""


class Policy:
    name = "base"

    def choose(self, call, free_ambulances, state):
        """Return (ambulance, hospital_index, info_dict)."""
        raise NotImplementedError


class StateView:
    """What a policy may see at decision time."""

    def __init__(self, sim):
        self._sim = sim

    @property
    def now(self):
        return self._sim.env.now

    @property
    def world(self):
        return self._sim.world

    @property
    def cfg(self):
        return self._sim.cfg

    @property
    def seed(self):
        return self._sim.seed

    def congestion(self, t=None):
        return self._sim.congestion(self.now if t is None else t)

    @property
    def travel_model(self):
        """Prediction side only: use .predict() and .factors_from_u(), never true_factor()."""
        return self._sim.travel

    def clock_hour(self, t=None):
        return self._sim.clock_hour(self.now if t is None else t)

    def load_ratio(self):
        return self._sim.load_ratio(self.now)

    def hospital_status(self):
        """Per hospital, what a dispatcher could know right now (no future, no exact release times).

        busy: bays in use; bays: capacity; queued: patients waiting for a bay;
        inbound: ESTIMATED arrival times (s) of our ambulances already heading there.
        """
        now = self.now
        out = []
        for i, h in enumerate(self._sim.hospitals):
            inbound = [c.est_hosp_arrival for c in self._sim.in_flight.values() if c.log["hospital"] == i]
            out.append({"busy": h.res.count, "bays": h.capacity, "queued": len(h.res.queue),
                        "inbound_est": sorted(max(now, t) for t in inbound)})
        return out

    def oracle_truth(self):
        """ORACLE ONLY: true time-to-handover per (ambulance id, hospital) for the current call."""
        return self._sim._hindsight
