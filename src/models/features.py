"""Feature engineering for the NYC travel-time models (plan sections 7.3, 7.4, 8.7).

Two feature sets:
  FULL      NYC-only features (borough, dispatch area, call type). Best NYC accuracy.
            Used only to report how well travel time can be predicted on NYC data.
  TRANSFER  Features that also exist inside the Bengaluru simulator: clock hour, day of
            week, severity level and system load. This model predicts a RELATIVE travel
            factor (how much slower than usual), which is what the simulator uses.

Leakage rule: only information known when the ambulance is assigned. No on-scene or
later timestamps are used as features.
"""
import numpy as np
import pandas as pd

LEVEL_CODE = {"critical": 0, "urgent": 1, "non_urgent": 2}
HOUR_BANDS = [(0, 6), (6, 12), (12, 18), (18, 24)]

TRANSFER_FEATURES = ["hour_sin", "hour_cos", "hour", "dow", "weekend", "sev_level", "load_ratio"]
# No "month": with only 3 months of data the test month is barely seen in training.
FULL_FEATURES = TRANSFER_FEATURES + ["sev_code", "borough", "dispatch_area", "call_type"]
CATEGORICAL = ["borough", "dispatch_area", "call_type"]


def hour_band(hour):
    for i, (a, b) in enumerate(HOUR_BANDS):
        if a <= hour < b:
            return i
    return len(HOUR_BANDS) - 1


def sev_level_from_code(code, severity_map):
    for level, codes in severity_map.items():
        if code in codes:
            return LEVEL_CODE[level]
    return LEVEL_CODE["non_urgent"]


def time_features(hour, dow):
    hour = np.asarray(hour, dtype=float)
    return {
        "hour": hour,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow": np.asarray(dow, dtype=float),
        "weekend": (np.asarray(dow) >= 5).astype(float),
    }


def rolling_load(df):
    """Calls in the same borough during the previous 60 minutes (current call excluded)."""
    out = pd.Series(0.0, index=df.index)
    for _, g in df.groupby("borough"):
        g = g.sort_values("incident_datetime")
        s = pd.Series(1.0, index=g["incident_datetime"].values)
        counts = s.rolling("60min").count().values - 1
        out.loc[g.index] = counts
    return out


def build_nyc_features(df, severity_map, train_mask, top_call_types=25):
    """Add feature columns. Rates and category lists are fitted on the training rows only."""
    df = df.copy()
    df["hour"] = df["incident_datetime"].dt.hour
    df["dow"] = df["incident_datetime"].dt.day_of_week
    for k, v in time_features(df["hour"], df["dow"]).items():
        df[k] = v
    df["month"] = df["incident_datetime"].dt.month.astype(float)
    df["sev_code"] = df["initial_severity_level_code"].astype(float)
    df["sev_level"] = df["initial_severity_level_code"].map(lambda c: sev_level_from_code(int(c), severity_map)).astype(float)

    # System load as a ratio to the usual number of calls for that borough and hour.
    df["calls_prev_60min"] = rolling_load(df)
    train = df[train_mask]
    n_days = train["incident_datetime"].dt.normalize().nunique()
    usual = (train.groupby(["borough", "hour"]).size() / n_days).rename("usual_per_hour")
    df = df.join(usual, on=["borough", "hour"])
    df["load_ratio"] = (df["calls_prev_60min"] / df["usual_per_hour"].clip(lower=0.5)).astype(float)

    top = train["initial_call_type"].value_counts().index[:top_call_types]
    df["call_type"] = df["initial_call_type"].where(df["initial_call_type"].isin(top), "OTHER")
    df["dispatch_area"] = df["incident_dispatch_area"]
    categories = {
        "borough": sorted(train["borough"].dropna().unique()),
        "dispatch_area": sorted(train["incident_dispatch_area"].dropna().unique()),
        "call_type": list(dict.fromkeys(list(top) + ["OTHER"])),  # NYC already has an "OTHER" type
    }
    for c, cats in categories.items():
        # Values not seen in training become missing (XGBoost handles missing values).
        df[c] = pd.Categorical(df[c].where(df[c].isin(cats)), categories=cats)

    # Relative factor target: travel time / median travel time of the same dispatch area (train only).
    area_median = train.groupby("incident_dispatch_area")["incident_travel_tm_seconds_qy"].median()
    df["area_median_s"] = df["incident_dispatch_area"].map(area_median).astype(float)
    df["area_median_s"] = df["area_median_s"].fillna(float(train["incident_travel_tm_seconds_qy"].median()))
    df["travel_s"] = df["incident_travel_tm_seconds_qy"].astype(float)
    df["log_travel"] = np.log(df["travel_s"])
    df["log_factor"] = np.log(df["travel_s"] / df["area_median_s"])
    df["group"] = [f"{hour_band(h)}_{int(s)}" for h, s in zip(df["hour"], df["sev_level"])]
    return df


def sim_feature_row(hour, dow, sev_level, load_ratio):
    """One TRANSFER feature row for the simulator, in TRANSFER_FEATURES order."""
    tf = time_features([hour], [dow])
    row = {**{k: float(v[0]) for k, v in tf.items()}, "sev_level": float(sev_level), "load_ratio": float(load_ratio)}
    return [row[f] for f in TRANSFER_FEATURES]
