r"""RESQ-X Stage 3: hospital-aware, risk-aware dispatch with Monte Carlo what-if rollouts.

SIMULATION / research prototype. Not connected to real ambulances, hospitals or patients.

How to run (PowerShell, from the resqx folder; Stage 1 --prepare and Stage 2 --train done once):
    .\.venv\Scripts\Activate.ps1
    python run_stage3.py --tune                    # beta sweep on tuning seeds 101-105 (not the test seeds)
    python run_stage3.py --scenario all --seeds 10 # final comparison on seeds 1-10

Policies compared on identical call streams (plan section 12.1)
    P1_nearest        nearest free ambulance -> nearest hospital
    P2_myopic_eta     lowest ML-predicted ETA -> nearest hospital (same choices as P1, see Stage 2)
    P3_expected_only  RESQ-X rollouts, beta = 0 (expected time only)
    P4_resqx          RESQ-X rollouts, beta from config (expected time + CVaR tail risk)
    P5_oracle         knows the true outcome of each pair for the current call (upper bound, not real)

Outputs
    results/tables/stage3_summary.csv, stage3_per_seed.csv    all metrics, mean and 95% CI
    results/tables/stage3_paired.csv                          P4 minus each baseline, paired by seed
    results/tables/stage3_beta_sweep.csv                      from --tune
    results/figures/stage3_*.png
    results/raw/stage3_*_calls.csv                            per call, incl. RESQ-X explanation text
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT, load_base, load_scenarios, path
from src.experiments.run_all import paired_comparison, run
from src.policies.myopic import MyopicETAPolicy
from src.policies.nearest import NearestPolicy
from src.policies.resqx import ExpectedOnlyPolicy, OraclePolicy, RESQXPolicy

POLICIES = [NearestPolicy, MyopicETAPolicy, ExpectedOnlyPolicy, RESQXPolicy, OraclePolicy]
KEY_METRICS = ["handover_mean", "handover_p95", "resp_mean", "resp_p90", "hosp_wait_mean", "unserved_pct", "regret_mean"]


def beta_policy(beta):
    return type(f"RESQX_beta{beta}", (RESQXPolicy,), {"name": f"P4_beta_{beta}", "beta": beta})


def tune(scenarios):
    betas = [0.0, 0.25, 0.5, 0.75, 1.0]
    agg, _ = run(scenarios, 5, 101, [beta_policy(b) for b in betas], "learned", "stage3_tune", save_raw=False, quiet=True)
    agg["beta"] = agg["policy"].str.replace("P4_beta_", "").astype(float)
    cols = ["scenario", "beta", "handover_mean", "handover_p95", "resp_mean", "hosp_wait_mean", "regret_mean"]
    out = agg[cols]
    tables = path(load_base(), "results_dir") / "tables"
    out.to_csv(tables / "stage3_beta_sweep.csv", index=False)
    avg = out.groupby("beta")[["handover_mean", "handover_p95"]].mean()
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print("\nBeta sweep on tuning seeds 101-105 (minutes):")
        print(out.to_string(index=False))
        print("\nAverage over scenarios:")
        print(avg.to_string())
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(avg["handover_mean"], avg["handover_p95"], "o-")
    for b, r in avg.iterrows():
        ax.annotate(f"beta={b}", (r["handover_mean"], r["handover_p95"]), fontsize=8)
    ax.set(xlabel="mean time-to-handover (min)", ylabel="P95 time-to-handover (min)", title="Risk weight trade-off (tuning seeds)")
    fig.tight_layout()
    fig.savefig(path(load_base(), "results_dir") / "figures" / "stage3_beta_tradeoff.png", dpi=150)
    print(f"\nSaved results/tables/stage3_beta_sweep.csv. Set resqx.beta in config/base.yaml, then run the final test.")


def tune_flags(scenarios):
    """Choose the low-confidence rule on tuning seeds 101-105.

    A useful flag picks out the calls where RESQ-X's choice was actually poor (high regret),
    without flagging most calls. For each candidate rule we report the flag rate and the mean
    regret of flagged vs unflagged calls.
    """
    import numpy as np
    from src.config import apply_scenario
    from src.metrics.metrics import call_log
    from src.models.predictor import TravelModel
    from src.sim.call_generator import generate_calls
    from src.sim.simulator import Simulation
    from src.sim.world import load_world

    base = load_base()
    frames = []
    for name in scenarios:
        cfg = apply_scenario(base, name)
        cfg["sim"]["travel_model"] = "learned"
        world, tm = load_world(cfg), None
        tm = TravelModel(cfg)
        for seed in range(101, 106):
            calls = generate_calls(cfg, world, seed, base["fleet"]["n_ambulances"])
            df = call_log(Simulation(cfg, world, calls, RESQXPolicy(), seed, travel_model=tm).run())
            frames.append(df.assign(scenario=name, seed=seed))
    d = pd.concat(frames).dropna(subset=["regret_min", "rx_gap_pct", "rx_win_prob"])
    rows = []
    for gap in (1, 2, 5, 10):
        for win in (0.55, 0.6, 0.7, 0.8):
            for rule in ("or", "and"):
                a, b = d.rx_gap_pct < gap, d.rx_win_prob < win
                f = (a | b) if rule == "or" else (a & b)
                if f.all() or not f.any():
                    continue
                rows.append({"close_call_pct": gap, "min_win_prob": win, "flag_rule": rule,
                             "flag_rate_pct": 100 * f.mean(),
                             "regret_flagged": d.regret_min[f].mean(), "regret_unflagged": d.regret_min[~f].mean(),
                             "share_of_all_regret_pct": 100 * d.regret_min[f].sum() / d.regret_min.sum()})
    out = pd.DataFrame(rows)
    out["regret_ratio"] = out.regret_flagged / out.regret_unflagged
    # Correlation check: are the raw confidence signals related to regret at all?
    from scipy.stats import spearmanr
    rho_gap = spearmanr(d.rx_gap_pct, d.regret_min).statistic
    rho_win = spearmanr(d.rx_win_prob, d.regret_min).statistic
    tables = path(base, "results_dir") / "tables"
    out.sort_values("regret_ratio", ascending=False).to_csv(tables / "stage3_flag_tuning.csv", index=False)
    ok = out[out.flag_rate_pct.between(15, 35)].sort_values("regret_ratio", ascending=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(f"\n{len(d)} decisions on tuning seeds. Spearman correlation with regret: "
              f"gap_pct {rho_gap:.2f}, win_prob {rho_win:.2f} (negative = lower value, higher regret)")
        print("\nRules flagging 15-35% of calls, best separation first:")
        print(ok.head(8).to_string(index=False))
    print("\nSaved results/tables/stage3_flag_tuning.csv. Copy the chosen rule into config/base.yaml (resqx).")
    return ok


def _congestion(f):
    def hook(cfg):
        cfg["congestion_by_hour"] = [c * f for c in cfg["congestion_by_hour"]]
    return hook


def _residuals(f):
    def hook(cfg):
        cfg["sim"]["residual_scale"] = cfg["sim"].get("residual_scale", 1.0) * f
    return hook


def _walkins(f):
    def hook(cfg):
        import copy
        cfg["hospitals_belief"] = copy.deepcopy(cfg["hospitals"])          # RESQ-X keeps the old belief
        cfg["hospitals"]["background_per_hour"] = [r * f for r in cfg["hospitals"]["background_per_hour"]]
    return hook


# Plan section 8.7: does the RESQ-X advantage survive when our assumptions are wrong?
SENSITIVITY = {
    "base": (None, "assumptions as in config/base.yaml"),
    "congestion_x0.7": (_congestion(0.7), "Bengaluru congestion 30% lower than assumed (whole world)"),
    "congestion_x1.3": (_congestion(1.3), "Bengaluru congestion 30% higher than assumed (whole world)"),
    "traffic_noise_x1.5": (_residuals(1.5), "true travel times 1.5x noisier than the model believes"),
    "walkins_x1.3_unknown": (_walkins(1.3), "hospital walk-ins 30% higher than RESQ-X believes"),
    "walkins_x0.7_unknown": (_walkins(0.7), "hospital walk-ins 30% lower than RESQ-X believes"),
}


def sensitivity(scenarios, n_seeds):
    from src.experiments.run_all import paired_comparison
    tables = path(load_base(), "results_dir") / "tables"
    rows = []
    for name, (hook, desc) in SENSITIVITY.items():
        print(f"\n[{name}] {desc}")
        _, per_seed = run(scenarios, n_seeds, 1, [NearestPolicy, RESQXPolicy], "learned", f"stage3_sens_{name}",
                          save_raw=False, quiet=True, cfg_hook=hook)
        p = paired_comparison(per_seed, "P4_resqx", ["P1_nearest"], ["handover_mean", "handover_p95", "resp_mean", "hosp_wait_mean"])
        means = per_seed.groupby(["scenario", "policy"])["handover_mean"].mean().unstack()
        for _, r in p.iterrows():
            rows.append({"variant": name, "description": desc, **r.to_dict(),
                         "nearest_handover": means.loc[r.scenario, "P1_nearest"] if r.metric == "handover_mean" else None,
                         "resqx_handover": means.loc[r.scenario, "P4_resqx"] if r.metric == "handover_mean" else None})
        show = p[p.metric == "handover_mean"][["scenario", "mean_diff", "ci95", "better_in_seeds", "worse_in_seeds", "wilcoxon_p"]]
        with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
            print(show.to_string(index=False))
    out = pd.DataFrame(rows)
    out.to_csv(tables / "stage3_sensitivity.csv", index=False)
    h = out[out.metric == "handover_mean"].pivot(index="scenario", columns="variant", values="mean_diff")
    h = h[list(SENSITIVITY)]
    with pd.option_context("display.width", 250, "display.float_format", "{:.1f}".format):
        print("\nRESQ-X minus Nearest, mean time-to-handover (min; negative = RESQ-X better):")
        print(h.to_string())
    fig, ax = plt.subplots(figsize=(10, 4))
    h.plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(ylabel="RESQ-X minus Nearest, mean handover (min)", xlabel="", title=f"Sensitivity of the RESQ-X gain ({n_seeds} seeds)")
    plt.xticks(rotation=0)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path(load_base(), "results_dir") / "figures" / "stage3_sensitivity.png", dpi=150)
    print("\nSaved results/tables/stage3_sensitivity.csv and results/figures/stage3_sensitivity.png")


def figures(agg):
    figs = path(load_base(), "results_dir") / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for metric, label in (("handover_mean", "mean time-to-handover (min)"), ("handover_p95", "P95 time-to-handover (min)"),
                          ("hosp_wait_mean", "mean hospital wait (min)")):
        piv = agg.pivot(index="scenario", columns="policy", values=metric)
        err = agg.pivot(index="scenario", columns="policy", values=metric + "_ci95")
        ax = piv.plot.bar(yerr=err, figsize=(9, 4), capsize=2)
        ax.set(ylabel=label, xlabel="", title=f"{label} by policy (10 seeds, 95% CI)")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(figs / f"stage3_{metric}.png", dpi=150)
        plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true", help="beta sweep on tuning seeds 101-105")
    ap.add_argument("--tune-flags", action="store_true", help="choose the low-confidence rule on seeds 101-105")
    ap.add_argument("--sensitivity", action="store_true", help="P1 vs P4 when assumptions are wrong (plan 8.7)")
    ap.add_argument("--scenario", default=None, help="scenario name from config/scenarios.yaml, or 'all'")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--first-seed", type=int, default=None)
    args = ap.parse_args()
    base = load_base()
    names_all = list(load_scenarios())
    if args.tune:
        tune(names_all)
    if args.tune_flags:
        tune_flags(names_all)
    if args.sensitivity:
        sensitivity(names_all, args.seeds or 10)
    if args.scenario:
        names = names_all if args.scenario == "all" else [args.scenario]
        n = args.seeds or base["seeds"]["default_count"]
        agg, per_seed = run(names, n, args.first_seed or base["seeds"]["first_seed"],
                            policies=POLICIES, travel_model="learned", tag="stage3")
        paired = paired_comparison(per_seed, "P4_resqx", ["P1_nearest", "P3_expected_only"], KEY_METRICS)
        tables = path(base, "results_dir") / "tables"
        paired.to_csv(tables / "stage3_paired.csv", index=False)
        with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
            print("\nP4 RESQ-X minus baseline, paired by seed (negative = RESQ-X better):")
            show = paired[paired.metric.isin(["handover_mean", "handover_p95", "resp_mean", "unserved_pct"])]
            print(show.to_string(index=False))
        figures(agg)
        print(f"\nSaved {(tables / 'stage3_paired.csv').relative_to(ROOT)} and figures in results/figures/")
    if not (args.tune or args.tune_flags or args.sensitivity or args.scenario):
        ap.print_help()


if __name__ == "__main__":
    main()
