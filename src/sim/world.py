"""Static world loaded from data/processed: road travel tables, facilities, NYC-derived stats."""
import json
from dataclasses import dataclass

import numpy as np

from src.config import path


@dataclass
class World:
    node_ids: np.ndarray        # OSM node id per index
    lat: np.ndarray
    lon: np.ndarray
    base_to_node: np.ndarray    # [n_bases, n_nodes] free-flow seconds
    node_to_hosp: np.ndarray    # [n_hosp, n_nodes] free-flow seconds (node -> hospital)
    hosp_to_node: np.ndarray    # [n_hosp, n_nodes] free-flow seconds (hospital -> node)
    hospitals: list
    bases: list
    stats: dict
    base_node_idx: np.ndarray   # node index of each base
    hosp_node_idx: np.ndarray   # node index of each hospital

    @property
    def n_nodes(self):
        return len(self.node_ids)


def load_world(cfg):
    proc = path(cfg, "processed_dir")
    tt_file, fac_file, stats_file = proc / "travel_tables.npz", proc / "facilities.json", proc / "nyc_ems_stats.json"
    for f in (tt_file, fac_file, stats_file):
        if not f.exists():
            raise FileNotFoundError(f"{f.name} missing. Run: python run_stage1.py --prepare")
    tt = np.load(tt_file)
    fac = json.loads(fac_file.read_text(encoding="utf-8"))
    stats = json.loads(stats_file.read_text(encoding="utf-8"))
    idx = {int(n): i for i, n in enumerate(tt["node_ids"])}
    return World(
        node_ids=tt["node_ids"], lat=tt["lat"], lon=tt["lon"],
        base_to_node=tt["base_to_node"], node_to_hosp=tt["node_to_hosp"], hosp_to_node=tt["hosp_to_node"],
        hospitals=fac["hospitals"], bases=fac["bases"], stats=stats,
        base_node_idx=np.array([idx[b["node"]] for b in fac["bases"]]),
        hosp_node_idx=np.array([idx[h["node"]] for h in fac["hospitals"]]),
    )
