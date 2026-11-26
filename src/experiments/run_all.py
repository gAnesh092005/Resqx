"""Run scenarios x seeds x policies on identical call streams and write result tables.

Used by run_stage1.py, run_stage2.py and run_stage3.py.
"""
import pandas as pd

from src.config import ROOT, apply_scenario, load_base, path
from src.metrics.metrics import aggregate, call_log, summarise
from src.models.predictor import TravelModel
from src.sim.call_generator import generate_calls
from src.sim.simulator import Simulation
from src.sim.world import load_world

SHOW = ["scenario", "policy", "seeds", "calls", "unreached", "resp_mean", "resp_p90", "resp_p95", "crit_resp_mean",
        "handover_mean", "handover_p95", "hosp_wait_mean", "unserved_pct", "coverage_pct",
        "utilisation_pct", "interval_coverage_pct", "scene_eta_mae_min", "differs_from_nearest_pct",
        "regret_mean", "regret_p90", "zero_regret_pct", "low_confidence_pct", "decision_ms_mean", "decision_ms_max"]


def run(scenarios, n_seeds, first_seed, policies, travel_model, tag, save_raw=True, quiet=False, cfg_hook=None):
    """cfg_hook(cfg) may change the scenario config before running (used by the sensitivity test)."""
    base = load_base()
    rows = []
    raw_dir = path(base, "results_dir") / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in scenarios:
        cfg = apply_scenario(base, name)
        cfg["sim"]["travel_model"] = travel_model
        if cfg_hook:
            cfg_hook(cfg)
        world = load_world(cfg)
        tm = TravelModel(cfg)                      # loaded once per scenario
        for seed in range(first_seed, first_seed + n_seeds):
            for P in policies:
                # Same seed -> same calls, same scene times, same trip "luck" for every policy.
                calls = generate_calls(cfg, world, seed, max_ambulances=base["fleet"]["n_ambulances"])
                sim = Simulation(cfg, world, calls, P(), seed, travel_model=tm).run()
                df = call_log(sim)
                if save_raw:
                    run_tag = f"{tag}_{name}_{P.name}_seed{seed}"
                    df.to_csv(raw_dir / f"{run_tag}_calls.csv", index=False)
                    pd.DataFrame(sim.samples).to_csv(raw_dir / f"{run_tag}_samples.csv", index=False)
                rows.append({"scenario": name, "policy": P.name, "seed": seed, **summarise(sim, df)})
            if not quiet:
                print(f"  {name} seed {seed}: " + ", ".join(
                    f"{r['policy']} handover {r['handover_mean']:.1f} min" for r in rows[-len(policies):]))

    tables = path(base, "results_dir") / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    per_seed = pd.DataFrame(rows)
    agg = aggregate(rows)
    if quiet:
        return agg, per_seed
    per_seed.to_csv(tables / f"{tag}_per_seed.csv", index=False)
    agg.to_csv(tables / f"{tag}_summary.csv", index=False)
    show = [c for c in SHOW if c in agg.columns]
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.1f}".format):
        print(f"\nSummary (mean across {n_seeds} seeds; minutes; calls after the 30-min warm-up):")
        print(agg[show].to_string(index=False))
    print(f"\nSaved {(tables / f'{tag}_summary.csv').relative_to(ROOT)} and per-call logs in results/raw/")
    return agg, per_seed


def paired_comparison(per_seed, proposed, baselines, metrics):
    """Paired difference per seed (proposed - baseline), mean, 95% CI and Wilcoxon p-value."""
    import numpy as np
    from scipy.stats import t as student_t, wilcoxon
    out = []
    for sc, g in per_seed.groupby("scenario", sort=False):
        p = g[g.policy == proposed].set_index("seed")
        for b in baselines:
            q = g[g.policy == b].set_index("seed")
            for m in metrics:
                d = (p[m] - q[m]).dropna()
                n = len(d)
                ci = student_t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                try:
                    pv = wilcoxon(d).pvalue if n > 1 and (d != 0).any() else np.nan
                except ValueError:
                    pv = np.nan
                out.append({"scenario": sc, "vs": b, "metric": m, "mean_diff": d.mean(), "ci95": ci,
                            "better_in_seeds": int((d < 0).sum()), "worse_in_seeds": int((d > 0).sum()),
                            "seeds": n, "wilcoxon_p": pv})
    return pd.DataFrame(out)
