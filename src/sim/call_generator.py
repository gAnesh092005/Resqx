"""Synthetic emergency calls with common random numbers.

All randomness that describes the "true world" is drawn here, per call, before any policy
runs: arrival time, location, severity, scene time, and one uniform number u in (0, 1) for
every possible trip (scene trip per ambulance, hospital trip per hospital, return trip).
The travel model turns u into a travel factor. Every policy therefore sees the same calls
and the same "luck" on the same trip.
"""
from dataclasses import dataclass, field

import numpy as np

LEVELS = ["critical", "urgent", "non_urgent"]
PRIORITY = {"critical": 0, "urgent": 1, "non_urgent": 2}


@dataclass
class Call:
    id: int
    t: float                 # arrival time, seconds from shift start
    node: int                # node index on the road graph
    severity: str
    scene_s: float           # true on-scene time
    u_scene: np.ndarray      # uniform per ambulance id (trip base -> scene)
    u_hosp: np.ndarray       # uniform per hospital (trip scene -> hospital)
    u_return: float          # uniform (trip hospital -> base)
    bay_z: float             # standard normal used for this patient's bay time
    log: dict = field(default_factory=dict)

    @property
    def sev_level(self):
        return PRIORITY[self.severity]


def expected_rate(cfg, world, t_s, with_surge=True):
    s = cfg["sim"]
    hour_of_shift = t_s / 3600
    clock_hour = int((s["start_hour"] + hour_of_shift) % 24)
    r = s["base_calls_per_hour"] * world.stats["hourly_shape"].get(str(clock_hour), 1.0)
    surge = s.get("surge")
    if with_surge and surge and surge["from_hour"] <= hour_of_shift < surge["to_hour"]:
        r *= surge["multiplier"]
    return r


def generate_calls(cfg, world, seed, max_ambulances):
    s = cfg["sim"]
    rng = np.random.default_rng([seed, 1])
    noise_rng = np.random.default_rng([seed, 2])
    horizon = s["shift_hours"] * 3600
    r_max = s["base_calls_per_hour"] * max(world.stats["hourly_shape"].values())
    if s.get("surge"):
        r_max *= s["surge"]["multiplier"]

    # Non-homogeneous Poisson arrivals by thinning.
    times, t = [], 0.0
    while True:
        t += rng.exponential(3600 / r_max)
        if t >= horizon:
            break
        if rng.random() < expected_rate(cfg, world, t) / r_max:
            times.append(t)

    share = world.stats["severity_level_share"]
    p = np.array([share.get(l, 0.0) for l in LEVELS]); p = p / p.sum()
    scene_stats = world.stats["scene_time_by_level"]
    n_hosp = len(world.hospitals)

    calls = []
    for i, t in enumerate(times):
        sev = LEVELS[rng.choice(3, p=p)]
        st = scene_stats[sev]
        scene_min = min(float(np.exp(rng.normal(st["log_mean"], st["log_std"]))), s["scene_time_cap_min"])
        calls.append(Call(
            id=i, t=t, node=int(rng.integers(world.n_nodes)), severity=sev, scene_s=scene_min * 60,
            u_scene=noise_rng.random(max_ambulances), u_hosp=noise_rng.random(n_hosp),
            u_return=float(noise_rng.random()), bay_z=float(noise_rng.normal()),
        ))
    return calls
