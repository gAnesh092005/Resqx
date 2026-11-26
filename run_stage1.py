r"""RESQ-X Stage 1: data + map + simulator + P1 nearest baseline (lognormal travel noise).

SIMULATION / research prototype. Not connected to real ambulances, hospitals or patients.

How to run (PowerShell, from the resqx folder):
    .\.venv\Scripts\Activate.ps1
    python run_stage1.py --prepare                 # download NYC sample + build Bengaluru map (once)
    python run_stage1.py --scenario S1_normal      # one scenario, default seeds
    python run_stage1.py --scenario all --seeds 10 # all five scenarios

Outputs
    results/raw/stage1_<scenario>_<policy>_seed<k>_calls.csv     one row per call
    results/raw/stage1_<scenario>_<policy>_seed<k>_samples.csv   coverage / hospital load every 5 min
    results/tables/stage1_per_seed.csv, stage1_summary.csv       metrics per seed / mean and 95% CI

Real: NYC EMS data (time patterns, severity mix, scene times), Bengaluru OSM road network,
OSM hospital and fire-station locations. Synthetic: ambulances, hospital capacity and load,
patients, call locations, Bengaluru congestion multipliers. See config/base.yaml.
"""
import argparse
import sys

from src.config import load_base, load_scenarios
from src.experiments.run_all import run
from src.policies.nearest import NearestPolicy


def prepare(refresh):
    from src.data import load_ems
    from src.geo import build_map
    sys.argv = [sys.argv[0]] + (["--refresh"] if refresh else [])
    load_ems.main()
    build_map.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true", help="download data and build the map")
    ap.add_argument("--refresh", action="store_true", help="with --prepare: download again")
    ap.add_argument("--scenario", default=None, help="scenario name from config/scenarios.yaml, or 'all'")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--first-seed", type=int, default=None)
    args = ap.parse_args()
    base = load_base()
    if args.prepare:
        prepare(args.refresh)
    if args.scenario:
        names = list(load_scenarios()) if args.scenario == "all" else [args.scenario]
        run(names, args.seeds or base["seeds"]["default_count"], args.first_seed or base["seeds"]["first_seed"],
            policies=[NearestPolicy], travel_model="lognormal", tag="stage1")
    if not args.prepare and not args.scenario:
        ap.print_help()


if __name__ == "__main__":
    main()
