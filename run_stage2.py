r"""RESQ-X Stage 2: XGBoost travel-time model + conformal 90% intervals, used in the simulator.

SIMULATION / research prototype. Not connected to real ambulances, hospitals or patients.

How to run (PowerShell, from the resqx folder; Stage 1 --prepare must have been run once):
    .\.venv\Scripts\Activate.ps1
    python run_stage2.py --train                   # train + evaluate models on NYC data (about 1-3 min)
    python run_stage2.py --scenario all --seeds 10 # simulate P1 Nearest and P2 Myopic-ETA

What changes from Stage 1
    Travel time = free-flow road time x Bengaluru congestion(hour) x factor, where the factor
    now comes from the NYC-trained model (hour, day, severity, system load) plus a residual
    drawn from the model's calibration errors, instead of an assumed lognormal.
    Every scene trip also gets a predicted 90% interval; the run reports how often the true
    simulated drive time falls inside it ("interval_coverage_pct").

Outputs
    models/m1_full.json, models/m1_transfer.json, models/travel_model_meta.json
    results/tables/stage2_model_metrics.csv, stage2_coverage_by_group.csv
    results/figures/stage2_pred_vs_actual.png, stage2_residuals.png, stage2_feature_importance.png
    results/tables/stage2_per_seed.csv, stage2_summary.csv
"""
import argparse

from src.config import load_base, load_scenarios
from src.experiments.run_all import run
from src.policies.myopic import MyopicETAPolicy
from src.policies.nearest import NearestPolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true", help="train and evaluate the travel-time models")
    ap.add_argument("--scenario", default=None, help="scenario name from config/scenarios.yaml, or 'all'")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--first-seed", type=int, default=None)
    args = ap.parse_args()
    base = load_base()
    if args.train:
        from src.models import travel_time
        travel_time.main()
    if args.scenario:
        names = list(load_scenarios()) if args.scenario == "all" else [args.scenario]
        run(names, args.seeds or base["seeds"]["default_count"], args.first_seed or base["seeds"]["first_seed"],
            policies=[NearestPolicy, MyopicETAPolicy], travel_model="learned", tag="stage2")
    if not args.train and not args.scenario:
        ap.print_help()


if __name__ == "__main__":
    main()
