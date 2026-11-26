"""Load base.yaml and apply a scenario from scenarios.yaml."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


def load_base():
    with open(CONFIG_DIR / "base.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_scenarios():
    with open(CONFIG_DIR / "scenarios.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg, key):
    """Absolute path for an entry in cfg['paths']."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def apply_scenario(base, name):
    """Return a copy of base config with the scenario's changes applied."""
    scenarios = load_scenarios()
    if name not in scenarios:
        raise ValueError(f"Unknown scenario {name}. Options: {list(scenarios)}")
    sc = scenarios[name] or {}
    cfg = copy.deepcopy(base)
    cfg["scenario"] = {"name": name, "description": sc.get("description", "")}

    if "fleet_factor" in sc:
        cfg["fleet"]["n_ambulances"] = max(1, round(cfg["fleet"]["n_ambulances"] * sc["fleet_factor"]))
    if "hospital_overload" in sc:
        ho = sc["hospital_overload"]
        cfg["hospitals"]["background_per_hour"][ho["hospital_index"]] = ho["background_per_hour"]
    if "travel_noise_factor" in sc:
        # Truth gets heavier tails than the model assumes ("mismatched world", plan 10.5).
        cfg["sim"]["residual_scale"] = sc["travel_noise_factor"]
    cfg["sim"]["surge"] = sc.get("surge")
    return cfg
