"""Route geometry and per-run ambulance timelines, used by the API (src/api/service.py).

Routes: real Bengaluru road paths (shortest free-flow path on the OSM graph). Each leg of an
ambulance trip gets the simulated start and end time, so the frontend can move the ambulance
along the route at the simulated speed (spread in proportion to free-flow edge times).
"""
from datetime import datetime, timedelta

import networkx as nx
import numpy as np
import osmnx as ox

from src.config import path


class Geo:
    """Road graph + shortest-path trees from every base and hospital (built once)."""

    def __init__(self, cfg, world):
        self.world = world
        self.G = ox.io.load_graphml(path(cfg, "processed_dir") / "bengaluru_drive.graphml")
        G, R = self.G, self.G.reverse(copy=False)
        self.base_tree = {b["node"]: nx.dijkstra_predecessor_and_distance(G, b["node"], weight="travel_time")[0]
                          for b in world.bases}
        self.hosp_tree = {h["node"]: nx.dijkstra_predecessor_and_distance(G, h["node"], weight="travel_time")[0]
                          for h in world.hospitals}
        self.to_hosp_tree = {h["node"]: nx.dijkstra_predecessor_and_distance(R, h["node"], weight="travel_time")[0]
                             for h in world.hospitals}
        self._roads = None

    def osm(self, idx):
        return int(self.world.node_ids[idx])

    def latlon(self, osm_node):
        d = self.G.nodes[osm_node]
        return d["y"], d["x"]

    def _edge_time(self, u, v):
        return min(d.get("travel_time", 1.0) for d in self.G.get_edge_data(u, v).values())

    def route_from(self, src, dst):
        """Path src -> dst using the forward tree rooted at src (a base or hospital)."""
        pred = self.base_tree.get(src) or self.hosp_tree[src]
        nodes = [dst]
        while nodes[-1] != src:
            nodes.append(pred[nodes[-1]][0])
        return nodes[::-1]

    def route_to_hosp(self, src, hosp):
        """Path src -> hospital using the reverse tree rooted at the hospital."""
        pred = self.to_hosp_tree[hosp]
        nodes = [src]
        while nodes[-1] != hosp:
            nodes.append(pred[nodes[-1]][0])
        return nodes

    def polyline(self, nodes):
        """(coords [(lat, lon)], cumulative share of free-flow time at each point)."""
        coords = [self.latlon(n) for n in nodes]
        if len(nodes) < 2:
            return coords, np.array([0.0])
        t = np.cumsum([0.0] + [self._edge_time(u, v) for u, v in zip(nodes, nodes[1:])])
        return coords, t / t[-1] if t[-1] > 0 else np.linspace(0, 1, len(nodes))

    def major_roads(self):
        """Main roads as GeoJSON (map background that works without internet map tiles)."""
        if self._roads is None:
            keep = {"trunk", "primary", "secondary", "motorway", "trunk_link", "primary_link"}
            feats = []
            for u, v, d in self.G.edges(data=True):
                hw = d.get("highway")
                hw = hw if isinstance(hw, str) else (hw[0] if hw else "")
                if hw in keep:
                    if "geometry" in d:
                        xy = list(d["geometry"].coords)
                    else:
                        xy = [(self.G.nodes[u]["x"], self.G.nodes[u]["y"]), (self.G.nodes[v]["x"], self.G.nodes[v]["y"])]
                    feats.append({"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": xy}})
            self._roads = {"type": "FeatureCollection", "features": feats}
        return self._roads


class Timeline:
    """Route legs (with simulated start/end times) of every ambulance in one run."""

    def __init__(self, sim, df, geo):
        w = sim.world
        horizon = sim.horizon
        self.legs = {a.id: [] for a in sim.ambulances}     # amb -> [(t0, t1, status, coords, frac, call_id)]
        for _, r in df.dropna(subset=["t_dispatch"]).iterrows():
            amb, h = int(r.ambulance), int(r.hospital)
            base_n = w.bases[int(r.base)]["node"]
            scene_n = geo.osm(int(r.node))
            hosp_n = w.hospitals[h]["node"]
            end = lambda x: horizon if np.isnan(x) else x
            t = [r.t_dispatch, end(r.t_scene), end(r.t_leave_scene), end(r.t_hosp), end(r.t_handover), end(r.t_back)]
            spec = [("to scene", geo.route_from(base_n, scene_n)), ("on scene", [scene_n]),
                    ("to hospital", geo.route_to_hosp(scene_n, hosp_n)), ("at hospital", [hosp_n]),
                    ("returning", geo.route_from(hosp_n, base_n))]
            for (status, nodes), t0, t1 in zip(spec, t[:-1], t[1:]):
                if t1 > t0:
                    coords, frac = geo.polyline(nodes)
                    self.legs[amb].append((t0, t1, status, coords, frac, int(r.call_id)))
        for legs in self.legs.values():
            legs.sort(key=lambda x: x[0])
        self.last_event = max([l[-1][1] for l in self.legs.values() if l] + [sim.cfg["sim"]["shift_hours"] * 3600])


def clock(cfg, t_s):
    """Simulated wall-clock datetime for t seconds after shift start."""
    s = cfg["sim"]
    base = datetime.fromisoformat(s.get("display_date", "2026-10-14")) + timedelta(hours=s["start_hour"])
    return base + timedelta(seconds=float(t_s))
