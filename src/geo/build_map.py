"""Build the Bengaluru road graph, pick hospitals and ambulance bases, precompute travel times.

Run:  python -m src.geo.build_map            (uses cached graph if present)
      python -m src.geo.build_map --refresh  (download again from OpenStreetMap)

Outputs (data/processed/)
  bengaluru_drive.graphml   road graph with speed_kph and travel_time (seconds, free-flow)
  facilities.json           chosen hospitals and bases (name, lat, lon, node, synthetic flag)
  travel_tables.npz         free-flow seconds: base->node, node->hospital, hospital->node

Map data (c) OpenStreetMap contributors, ODbL. Hospital load and ambulances are simulated.
"""
import argparse
import json
import math
import re

import networkx as nx
import numpy as np
import osmnx as ox

from src.config import ROOT, load_base, path

# Keep OSMnx's download cache inside data/ instead of a "cache" folder in the project root.
ox.settings.cache_folder = str(ROOT / "data" / "osm_cache")


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_graph(cfg, refresh):
    gfile = path(cfg, "processed_dir") / "bengaluru_drive.graphml"
    if gfile.exists() and not refresh:
        print(f"Using cached graph: {gfile.relative_to(ROOT)}")
        return ox.io.load_graphml(gfile), gfile
    m = cfg["map"]
    center = (m["center_lat"], m["center_lon"])
    print(f"Downloading drive network within {m['dist_m']} m of {center} ...")
    G = ox.graph_from_point(center, dist=m["dist_m"], network_type=m["network_type"])
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.routing.add_edge_speeds(G, hwy_speeds=m["hwy_speeds"], fallback=m["fallback_speed_kph"])
    G = ox.routing.add_edge_travel_times(G)
    ox.io.save_graphml(G, gfile)
    return G, gfile


def osm_points(center, dist, tags):
    """Return list of (name, lat, lon) for OSM features matching tags."""
    try:
        gdf = ox.features_from_point(center, tags=tags, dist=dist)
    except Exception as e:  # osmnx raises if nothing matches
        print(f"  no features for {tags}: {e}")
        return []
    pts = []
    for _, row in gdf.iterrows():
        p = row.geometry.representative_point()
        name = row.get("name") if isinstance(row.get("name"), str) else None
        pts.append((name, p.y, p.x))
    return pts


# Name words that suggest a specialty hospital without a general emergency department.
NOT_EMERGENCY_WORDS = ("eye", "vision", "dental", "dent", "skin", "derma", "ortho clinic", "ivf",
                       "fertility", "maternity", "nursing home", "clinic", "diagnostic", "ayur",
                       "homoeo", "homeo", "physio", "rehab", "psychiat", "cosmetic", "hair", "ent ",
                       "oncology", "cancer", "women", "children", "veterinary", "leprosy")
# Whole words only (e.g. "ent" must not match "accident", "dent" must not match "student").
NOT_EMERGENCY_RE = re.compile(r"\b(" + "|".join(re.escape(w.strip()) for w in NOT_EMERGENCY_WORDS) + r")\b")
MIN_FOOTPRINT_M2 = 1500   # a mapped building of at least this size (rules out bare map points)


def emergency_hospitals(center, dist):
    """Named OSM hospitals that are tagged emergency=yes and have a building footprint, largest first.

    Rules (heuristic, but every rule is checkable on openstreetmap.org):
      - amenity=hospital AND emergency=yes in OSM;
      - mapped as a building of >= MIN_FOOTPRINT_M2 (points have no size information);
      - not a specialty hospital (name words above, or a healthcare:speciality tag other than general).
    Footprint area is only a rough size proxy. Verify the chosen hospitals by hand before the demo.
    """
    try:
        gdf = ox.features_from_point(center, tags={"amenity": "hospital"}, dist=dist)
    except Exception as e:
        print(f"  no hospitals found: {e}")
        return []
    area = gdf.to_crs(gdf.estimate_utm_crs()).geometry.area
    rows, seen = [], set()
    for (_, row), a in zip(gdf.iterrows(), area):
        name = row.get("name")
        if not isinstance(name, str) or name in seen:
            continue
        if (row.get("emergency") if "emergency" in gdf.columns else None) != "yes":
            continue
        spec = row.get("healthcare:speciality") if "healthcare:speciality" in gdf.columns else None
        if isinstance(spec, str) and spec.strip().lower() not in ("general", "emergency"):
            continue
        if NOT_EMERGENCY_RE.search(name.lower()):
            continue
        if a < MIN_FOOTPRINT_M2:
            continue
        seen.add(name)
        p = row.geometry.representative_point()
        rows.append((name, p.y, p.x, float(a)))
    rows.sort(key=lambda r: -r[3])
    for n, la, lo, a in rows:
        print(f"    candidate: {n}  ({a:,.0f} m2)")
    return [(n, la, lo) for n, la, lo, _ in rows[:15]]


def spread_select(cands, k, center, min_sep_m):
    """First pick the candidate closest to the centre, then greedily add the farthest one."""
    if not cands:
        return []
    chosen = [min(cands, key=lambda c: haversine_m(c[1], c[2], *center))]
    while len(chosen) < k:
        best, best_d = None, -1.0
        for c in cands:
            if c in chosen:
                continue
            d = min(haversine_m(c[1], c[2], s[1], s[2]) for s in chosen)
            if d > best_d:
                best, best_d = c, d
        if best is None or best_d < min_sep_m:
            break
        chosen.append(best)
    return chosen


def pick_facilities(cfg, G):
    m = cfg["map"]
    center = (m["center_lat"], m["center_lon"])
    # Hospitals: up to 15 likely-emergency OSM hospitals, then spread them out (1.2 km apart).
    hosp = emergency_hospitals(center, m["dist_m"] * 0.8)
    print(f"  OSM hospital candidates after filtering: {len(hosp)}")
    hospitals = spread_select(hosp, m["n_hospitals"], center, 1200)

    # Bases: OSM ambulance stations or fire stations; fill the rest with synthetic bases.
    base_c = osm_points(center, m["dist_m"] * 0.8, {"emergency": "ambulance_station"})
    base_c += osm_points(center, m["dist_m"] * 0.8, {"amenity": "fire_station"})
    print(f"  OSM ambulance/fire stations found: {len(base_c)}")
    bases = [(n or "OSM station", la, lo, False) for n, la, lo in spread_select(base_c, m["n_bases"], center, 1500)]

    if len(bases) < m["n_bases"]:
        # Synthetic bases: graph nodes spread over the area, away from existing bases.
        nodes = [(n, d["y"], d["x"]) for n, d in G.nodes(data=True)]
        rng = np.random.default_rng(0)
        sample = [nodes[i] for i in rng.choice(len(nodes), size=min(3000, len(nodes)), replace=False)]
        inner = [s for s in sample if haversine_m(s[1], s[2], *center) < m["dist_m"] * 0.75]
        taken = [(b[1], b[2]) for b in bases] or [center]
        while len(bases) < m["n_bases"]:
            best = max(inner, key=lambda s: min(haversine_m(s[1], s[2], t[0], t[1]) for t in taken))
            bases.append((f"Synthetic base {len(bases) + 1}", best[1], best[2], True))
            taken.append((best[1], best[2]))

    def snap(items, synthetic_flags):
        out = []
        for (name, lat, lon), syn in zip(items, synthetic_flags):
            node = int(ox.distance.nearest_nodes(G, X=lon, Y=lat))
            out.append({"name": name, "lat": round(lat, 6), "lon": round(lon, 6), "node": node, "synthetic_location": syn})
        return out

    hospitals = snap(hospitals, [False] * len(hospitals))
    bases = snap([(b[0], b[1], b[2]) for b in bases], [b[3] for b in bases])
    for i, h in enumerate(hospitals):
        h["id"] = f"H{i + 1}"
    for i, b in enumerate(bases):
        b["id"] = f"B{i + 1}"
    return hospitals, bases


def travel_tables(G, hospitals, bases):
    node_ids = list(G.nodes)
    idx = {n: i for i, n in enumerate(node_ids)}
    R = G.reverse(copy=False)

    def table(graph, src):
        d = nx.single_source_dijkstra_path_length(graph, src, weight="travel_time")
        arr = np.full(len(node_ids), np.inf)
        for n, t in d.items():
            arr[idx[n]] = t
        return arr

    base_to_node = np.vstack([table(G, b["node"]) for b in bases])
    node_to_hosp = np.vstack([table(R, h["node"]) for h in hospitals])
    hosp_to_node = np.vstack([table(G, h["node"]) for h in hospitals])
    return np.array(node_ids, dtype=np.int64), base_to_node, node_to_hosp, hosp_to_node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    cfg = load_base()
    G, gfile = build_graph(cfg, args.refresh)
    print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    hospitals, bases = pick_facilities(cfg, G)
    node_ids, b2n, n2h, h2n = travel_tables(G, hospitals, bases)
    lat = np.array([G.nodes[n]["y"] for n in node_ids])
    lon = np.array([G.nodes[n]["x"] for n in node_ids])

    out = path(cfg, "processed_dir")
    np.savez_compressed(out / "travel_tables.npz", node_ids=node_ids, lat=lat, lon=lon,
                        base_to_node=b2n, node_to_hosp=n2h, hosp_to_node=h2n)
    (out / "facilities.json").write_text(json.dumps(
        {"hospitals": hospitals, "bases": bases,
         "note": "Hospital locations from OSM; capacity and load are synthetic. "
                 "Bases marked synthetic_location=true are placed by our code."}, indent=2), encoding="utf-8")

    print("\nHospitals:")
    for h in hospitals:
        print(f"  {h['id']}  {h['name']}  ({h['lat']}, {h['lon']})")
    print("Bases:")
    for b in bases:
        print(f"  {b['id']}  {b['name']}  synthetic={b['synthetic_location']}")
    finite = np.isfinite(b2n)
    print(f"\nFree-flow base->node minutes: median {np.median(b2n[finite]) / 60:.1f}, max {b2n[finite].max() / 60:.1f}")
    print(f"Unreachable entries: {int((~finite).sum())}")


if __name__ == "__main__":
    main()
