"""Download, clean and summarise a bounded sample of NYC EMS Incident Dispatch Data.

Run:  python -m src.data.load_ems           (uses cached raw file if present)
      python -m src.data.load_ems --refresh (download again)

Outputs
  data/raw/nyc_ems_raw.csv              raw download, never edited
  data/processed/nyc_ems_clean.parquet  cleaned rows (CSV if parquet is unavailable)
  data/processed/nyc_ems_stats.json     distributions used to calibrate the simulator
  data/README_data.txt                  download date, filter, row counts, licence note

Note: NYC removes exact incident locations (HIPAA), so this data has no coordinates.
It is used for time patterns and for the Stage 2 travel-time model, not for the map.
"""
import argparse
import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src.config import ROOT, load_base, path

DATETIME_COLS = [
    "incident_datetime", "first_assignment_datetime", "first_activation_datetime",
    "first_on_scene_datetime", "first_to_hosp_datetime", "first_hosp_arrival_datetime",
    "incident_close_datetime",
]
NUMERIC_COLS = [
    "initial_severity_level_code", "final_severity_level_code", "dispatch_response_seconds_qy",
    "incident_response_seconds_qy", "incident_travel_tm_seconds_qy",
]


def download(cfg, refresh=False):
    raw_file = path(cfg, "raw_dir") / "nyc_ems_raw.csv"
    if raw_file.exists() and not refresh:
        print(f"Using cached raw file: {raw_file}")
        return raw_file

    c = cfg["nyc_ems"]
    url = f"{c['base_url']}/{c['dataset_id']}.csv"
    where = f"incident_datetime between '{c['start']}' and '{c['end']}'"
    frames, offset = [], 0
    while offset < c["max_rows"]:
        params = {"$where": where, "$order": "incident_id", "$limit": c["page_size"], "$offset": offset}
        for attempt in range(3):
            try:
                r = requests.get(url, params=params, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"  request failed (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise
        page = pd.read_csv(io.StringIO(r.text), dtype=str)
        print(f"  downloaded rows {offset}..{offset + len(page)}")
        if page.empty:
            break
        frames.append(page)
        offset += len(page)
        if len(page) < c["page_size"]:
            break
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(raw_file, index=False)

    note = path(cfg, "raw_dir").parent / "README_data.txt"
    note.write_text(
        "NYC EMS Incident Dispatch Data (FDNY), dataset 76xm-jjuj, data.cityofnewyork.us\n"
        f"Downloaded (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
        f"Filter: {where}\n"
        f"Raw rows: {len(df)} (cap {c['max_rows']})\n"
        "Licence: NYC Open Data Terms of Use apply - check before publishing.\n"
        "Exact incident locations are removed by NYC (HIPAA); no coordinates.\n",
        encoding="utf-8",
    )
    return raw_file


def clean(cfg, raw_file):
    df = pd.read_csv(raw_file, dtype=str)
    log = [("raw rows", len(df))]
    for col in DATETIME_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates("incident_id"); log.append(("after removing duplicate incident_id", len(df)))
    df = df[df["valid_incident_rspns_time_indc"] == "Y"]; log.append(("valid incident response flag = Y", len(df)))
    df = df[df["incident_travel_tm_seconds_qy"] > 0]; log.append(("travel time present and > 0", len(df)))
    lo, hi = cfg["nyc_ems"]["min_travel_s"], cfg["nyc_ems"]["max_travel_s"]
    df = df[df["incident_travel_tm_seconds_qy"].between(lo, hi)]; log.append((f"travel time in [{lo}, {hi}] s", len(df)))

    df["scene_min"] = (df["first_to_hosp_datetime"] - df["first_on_scene_datetime"]).dt.total_seconds() / 60
    df["transport_min"] = (df["first_hosp_arrival_datetime"] - df["first_to_hosp_datetime"]).dt.total_seconds() / 60
    df["hosp_to_close_min"] = (df["incident_close_datetime"] - df["first_hosp_arrival_datetime"]).dt.total_seconds() / 60
    df["hour"] = df["incident_datetime"].dt.hour
    df["dow"] = df["incident_datetime"].dt.day_of_week

    out = path(cfg, "processed_dir") / "nyc_ems_clean.parquet"
    try:
        df.to_parquet(out, index=False)
    except ImportError:
        out = out.with_suffix(".csv")
        df.to_csv(out, index=False)
    return df, log, out


def severity_level(code, sev_map):
    for level, codes in sev_map.items():
        if code in codes:
            return level
    return None


def summarise(cfg, df, log):
    travel_min = df["incident_travel_tm_seconds_qy"] / 60
    n_days = max(1, df["incident_datetime"].dt.normalize().nunique())
    calls_per_hour = df.groupby("hour").size() / n_days
    shape = (calls_per_hour / calls_per_hour.mean()).round(4)

    codes = df["initial_severity_level_code"].dropna().astype(int)
    code_share = codes.value_counts(normalize=True).sort_index().round(4)
    levels = codes.map(lambda c: severity_level(c, cfg["severity_map"]))
    level_share = levels.value_counts(normalize=True).round(4)

    scene = df.loc[df["scene_min"].between(1, cfg["sim"]["scene_time_cap_min"]), ["scene_min"]].copy()
    scene["level"] = levels.reindex(scene.index)
    scene_stats = {}
    for lvl, g in scene.groupby("level"):
        x = np.log(g["scene_min"])
        scene_stats[lvl] = {"n": int(len(g)), "median_min": round(float(g["scene_min"].median()), 2),
                            "log_mean": round(float(x.mean()), 4), "log_std": round(float(x.std()), 4)}

    transport = df["transport_min"][df["transport_min"].between(1, 120)]
    hosp_close = df["hosp_to_close_min"][df["hosp_to_close_min"].between(1, 300)]
    stats = {
        "source": "NYC EMS Incident Dispatch Data (76xm-jjuj)",
        "period": [str(df["incident_datetime"].min()), str(df["incident_datetime"].max())],
        "cleaning_log": [{"step": s, "rows": int(n)} for s, n in log],
        "travel_time_min": {
            "mean": round(float(travel_min.mean()), 2), "median": round(float(travel_min.median()), 2),
            "p90": round(float(travel_min.quantile(0.9)), 2), "p95": round(float(travel_min.quantile(0.95)), 2)},
        "calls_per_day": round(len(df) / n_days, 1),
        "hourly_shape": {int(h): float(v) for h, v in shape.items()},
        "severity_code_share": {int(k): float(v) for k, v in code_share.items()},
        "severity_level_share": {str(k): float(v) for k, v in level_share.items()},
        "scene_time_by_level": scene_stats,
        "transport_min_median": round(float(transport.median()), 2) if len(transport) else None,
        "hosp_arrival_to_close_min_median": round(float(hosp_close.median()), 2) if len(hosp_close) else None,
        "note": "hosp_arrival_to_close includes handover, cleaning and paperwork; upper-bound proxy only.",
    }
    out = path(cfg, "processed_dir") / "nyc_ems_stats.json"
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download again")
    args = ap.parse_args()
    cfg = load_base()
    raw = download(cfg, args.refresh)
    df, log, clean_file = clean(cfg, raw)
    stats, stats_file = summarise(cfg, df, log)
    print("\nCleaning log:")
    for s, n in log:
        print(f"  {s:<40} {n:>9,}")
    t = stats["travel_time_min"]
    print(f"\nTravel time (min): mean {t['mean']}, median {t['median']}, P90 {t['p90']}, P95 {t['p95']}")
    print(f"Calls per day: {stats['calls_per_day']}")
    print(f"Severity levels: {stats['severity_level_share']}")
    print(f"Scene time by level: {stats['scene_time_by_level']}")
    print(f"\nSaved {clean_file.relative_to(ROOT)} and {stats_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
