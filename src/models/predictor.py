"""Travel-time factor model used inside the simulator.

Travel time of a trip = free-flow route time x Bengaluru congestion(hour) x factor.

  mode "lognormal"  Stage 1 assumption: factor ~ lognormal(mean 1, sigma from config).
  mode "learned"    Stage 2: factor = exp(M1_transfer prediction + residual), where the
                    residual is drawn from the conformal calibration residuals of the
                    same group (hour band x severity level). NYC patterns, Bengaluru roads.

Two different uses:
  predict(...)      what a policy is allowed to know: point factor and 90% interval.
  true_factor(...)  what actually happens in the simulated world (uses a pre-drawn uniform
                    number u per trip, so every policy faces the same "luck").
"""
import json
from functools import lru_cache

import numpy as np
import xgboost as xgb
from scipy.stats import norm

from src.config import ROOT
from src.models.features import hour_band, sim_feature_row


class TravelModel:
    def __init__(self, cfg):
        self.mode = cfg["sim"].get("travel_model", "lognormal")
        self.sigma = cfg["sim"]["travel_noise_sigma"]
        self.noise_scale = cfg["sim"].get("residual_scale", 1.0)   # >1 = heavier tails than the model expects
        self.dow = cfg["sim"].get("day_of_week", 2)
        if self.mode == "learned":
            meta_file = ROOT / "models" / "travel_model_meta.json"
            if not meta_file.exists():
                raise FileNotFoundError("models/travel_model_meta.json missing. Run: python run_stage2.py --train")
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.booster = xgb.Booster()
            self.booster.load_model(str(ROOT / "models" / "m1_transfer.json"))
            self.q = meta["q90_by_group"]
            self.res = {g: np.sort(np.array(r)) for g, r in meta["residuals_by_group"].items()}
            self.res_all = np.sort(np.concatenate(list(self.res.values())))

    @staticmethod
    def group(hour, sev_level):
        return f"{hour_band(hour)}_{int(sev_level)}"

    @lru_cache(maxsize=20000)
    def _log_pred(self, hour, sev_level, load_bin):
        row = np.array([sim_feature_row(hour, self.dow, sev_level, load_bin / 4)], dtype=float)
        return float(self.booster.inplace_predict(row)[0])

    def predict(self, hour, sev_level, load_ratio):
        """Return (point factor, lo90 factor, hi90 factor) known at decision time."""
        if self.mode == "lognormal":
            z = norm.ppf(0.95)
            mu = -self.sigma ** 2 / 2
            return float(np.exp(mu + self.sigma ** 2 / 2)), float(np.exp(mu - z * self.sigma)), float(np.exp(mu + z * self.sigma))
        lp = self._log_pred(int(hour), int(sev_level), int(round(min(load_ratio, 5.0) * 4)))
        q = self.q.get(self.group(hour, sev_level), self.q["_all"])
        return float(np.exp(lp)), float(np.exp(lp - q)), float(np.exp(lp + q))

    def residual_quantile(self, u, hour, sev_level):
        r = self.res.get(self.group(hour, sev_level), self.res_all)
        return float(np.quantile(r, u))

    def true_factor(self, u, hour, sev_level, load_ratio, scale=None):
        """Factor for quantile u. scale=None uses the world's noise_scale (truth)."""
        scale = self.noise_scale if scale is None else scale
        if self.mode == "lognormal":
            s = self.sigma * scale
            return float(np.exp(-s ** 2 / 2 + s * norm.ppf(u)))
        lp = self._log_pred(int(hour), int(sev_level), int(round(min(load_ratio, 5.0) * 4)))
        return float(np.exp(lp + scale * self.residual_quantile(u, hour, sev_level)))

    def factors_from_u(self, u, hour, sev_level, load_ratio):
        """Vectorised draws from what the MODEL believes (scale 1), for RESQ-X rollouts."""
        u = np.asarray(u, dtype=float)
        if self.mode == "lognormal":
            s = self.sigma
            return np.exp(-s ** 2 / 2 + s * norm.ppf(u))
        lp = self._log_pred(int(hour), int(sev_level), int(round(min(load_ratio, 5.0) * 4)))
        r = self.res.get(self.group(hour, sev_level), self.res_all)
        return np.exp(lp + np.quantile(r, u))
