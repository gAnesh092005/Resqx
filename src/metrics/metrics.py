"""Per-call log and summary metrics (plan section 12.3, Stage 1 subset)."""
import numpy as np
import pandas as pd


def call_log(sim):
    rows = []
    for c in sim.calls:
        r = {"call_id": c.id, "severity": c.severity, "node": c.node, **c.log}
        rows.append(r)
    df = pd.DataFrame(rows)
    for col in ["t_call", "t_dispatch", "t_scene", "t_leave_scene", "t_hosp", "t_bay", "t_handover", "t_back"]:
        if col not in df:
            df[col] = np.nan
    df["wait_dispatch_min"] = (df["t_dispatch"] - df["t_call"]) / 60
    df["response_min"] = (df["t_scene"] - df["t_call"]) / 60
    df["to_handover_min"] = (df["t_handover"] - df["t_call"]) / 60
    df["hosp_wait_min"] = (df["t_bay"] - df["t_hosp"]) / 60
    return df


def _coverage(m):
    """% of scene trips whose true drive time fell inside the predicted 90% interval."""
    need = ["pred_scene_lo_min", "pred_scene_hi_min", "true_scene_drive_min"]
    if not all(c in m for c in need):
        return np.nan
    x = m.dropna(subset=need)
    if not len(x):
        return np.nan
    inside = (x["true_scene_drive_min"] >= x["pred_scene_lo_min"]) & (x["true_scene_drive_min"] <= x["pred_scene_hi_min"])
    return float(100 * inside.mean())


def summarise(sim, df):
    """Metrics for calls after the warm-up.

    Censoring: a call that was never reached (or never handed over) before the simulation
    ended gets the time it had waited until the end as its value. This is a lower bound on
    its true time, so a policy cannot look faster by leaving calls unanswered.
    """
    s = sim.cfg["sim"]
    m = df[df["t_call"] >= s["warmup_min"] * 60].copy()    # exclude warm-up calls
    reached = m["response_min"].notna()
    waited_to_end = (sim.horizon - m["t_call"]) / 60
    m["resp_c"] = m["response_min"].fillna(waited_to_end)
    m["handover_c"] = m["to_handover_min"].fillna(waited_to_end)
    unserved = (~reached) | (m["response_min"] > s["unserved_threshold_min"])
    crit = m[m["severity"] == "critical"]

    def q(x, p):
        x = x.dropna()
        return float(x.quantile(p)) if len(x) else np.nan

    samples = pd.DataFrame(sim.samples)
    samples = samples[samples["t"] < s["shift_hours"] * 3600]   # shift only, not the drain period
    occ_cols = [c for c in samples.columns if c.endswith("_occ")]
    n_amb = len(sim.ambulances)
    return {
        "calls": int(len(m)),
        "unreached": int((~reached).sum()),
        "resp_mean": float(m["resp_c"].mean()),
        "resp_p90": q(m["resp_c"], 0.9),
        "resp_p95": q(m["resp_c"], 0.95),
        "crit_resp_mean": float(crit["resp_c"].mean()) if len(crit) else np.nan,
        "crit_resp_p90": q(crit["resp_c"], 0.9),
        "handover_mean": float(m["handover_c"].mean()),
        "handover_p90": q(m["handover_c"], 0.9),
        "handover_p95": q(m["handover_c"], 0.95),
        "hosp_wait_mean": float(m["hosp_wait_min"].mean()),
        "hosp_wait_p95": q(m["hosp_wait_min"], 0.95),
        "unserved": int(unserved.sum()),
        "unserved_pct": float(100 * unserved.mean()) if len(m) else np.nan,
        "coverage_pct": float(100 * samples["coverage"].mean()),
        # Share of ambulances not idle, averaged over the shift.
        "utilisation_pct": float(100 * (1 - samples["idle"].mean() / n_amb)),
        "busiest_hosp_avg_occ_pct": float(100 * samples[occ_cols].mean().max()) if occ_cols else np.nan,
        "interval_coverage_pct": _coverage(m),
        "scene_eta_mae_min": float((m["pred_scene_min"] - m["true_scene_drive_min"]).abs().mean())
        if "pred_scene_min" in m else np.nan,
        "differs_from_nearest_pct": float(100 * m["differs_from_nearest"].astype(float).mean())
        if "differs_from_nearest" in m and m["differs_from_nearest"].notna().any() else np.nan,
        # Per-call regret vs the best of the K nearest x all hospitals in hindsight (ignores knock-on effects).
        "regret_mean": float(m["regret_min"].mean()) if "regret_min" in m else np.nan,
        "regret_p90": q(m["regret_min"], 0.9) if "regret_min" in m else np.nan,
        "zero_regret_pct": float(100 * (m["regret_min"].dropna() < 1e-6).mean()) if "regret_min" in m else np.nan,
        "low_confidence_pct": float(100 * m["rx_low_confidence"].astype(float).mean())
        if "rx_low_confidence" in m and m["rx_low_confidence"].notna().any() else np.nan,
        "decision_ms_mean": float(np.mean(sim.decision_ms)) if sim.decision_ms else np.nan,
        "decision_ms_max": float(np.max(sim.decision_ms)) if sim.decision_ms else np.nan,
        "n_ambulances": n_amb,
    }


def aggregate(per_seed):
    """Mean and 95% CI half-width (Student t, n-1 df) across seeds for each metric."""
    from scipy.stats import t as student_t
    df = pd.DataFrame(per_seed)
    keys = ["scenario", "policy"]
    num = [c for c in df.columns if c not in keys + ["seed"]]
    out = []
    for (sc, po), g in df.groupby(keys, sort=False):
        row = {"scenario": sc, "policy": po, "seeds": len(g)}
        for c in num:
            x = g[c].astype(float)
            row[c] = x.mean()
            n = len(x)
            row[c + "_ci95"] = student_t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)
