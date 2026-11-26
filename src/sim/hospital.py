"""Synthetic hospital: emergency bays (SimPy Resource) + record of every patient.

Background patients (walk-ins and other services' ambulances) are drawn in advance for the
whole run from the seed, so every policy faces the same hospital load, and the "true"
future of a hospital queue can be replayed for regret and the hindsight oracle.

All parameters are synthetic (config/base.yaml -> hospitals).
"""
import numpy as np
import simpy


def lognormal_mean(rng, mean, sigma, size=None):
    """Lognormal draws with the given mean (not median)."""
    return np.exp(np.log(mean) - sigma ** 2 / 2 + sigma * rng.normal(size=size))


def residual_life(rng, mean, sigma, size=None):
    """Remaining time of a patient already in a bay at a random moment (stationary renewal).

    The current patient's total time is length-biased (lognormal with log-mean + sigma^2),
    and we are at a uniform point inside it.
    """
    mu = np.log(mean) - sigma ** 2 / 2 + sigma ** 2
    total = np.exp(mu + sigma * rng.normal(size=size))
    return total * rng.random(size)


class Hospital:
    def __init__(self, env, idx, cfg, seed, horizon_s):
        hc = cfg["hospitals"]
        self.idx = idx
        self.capacity = hc["bays"][idx]
        self.mean_s = hc["bay_time_mean_min"][idx] * 60
        self.sigma = hc["bay_time_sigma"]
        self.rate_per_s = hc["background_per_hour"][idx] / 3600
        self.handover_s = hc["handover_min"] * 60
        self.res = simpy.Resource(env, capacity=self.capacity)
        self.records = []          # dicts: kind, arrive, service, start, release

        rng = np.random.default_rng([seed, 10 + idx])
        # Warm start: patients already in bays at shift start.
        n_warm = rng.poisson(self.rate_per_s * self.mean_s) if self.rate_per_s > 0 else 0
        self.background = [(0.0, float(s)) for s in residual_life(rng, self.mean_s, self.sigma, n_warm)]
        t = 0.0
        while self.rate_per_s > 0:
            t += rng.exponential(1 / self.rate_per_s)
            if t >= horizon_s:
                break
            self.background.append((t, float(lognormal_mean(rng, self.mean_s, self.sigma))))

    def bay_time_s(self, z):
        """Bay time of one of our patients, from the call's pre-drawn normal z."""
        return float(np.exp(np.log(self.mean_s) - self.sigma ** 2 / 2 + self.sigma * z))

    def our_service_s(self, z):
        """A bay is held at least for the crew handover, otherwise for the patient's bay time."""
        return max(self.bay_time_s(z), self.handover_s)

    def occupants(self, now):
        return [r for r in self.records if r["start"] is not None and r["release"] > now]

    def queued(self, now):
        return [r for r in self.records if r["start"] is None and r["arrive"] <= now]
