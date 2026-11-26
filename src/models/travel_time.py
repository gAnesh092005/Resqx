"""Train and evaluate the travel-time models with conformal intervals (plan section 8).

Run:  python -m src.models.travel_time

Models (XGBoost, log-scale targets)
  M1_full      log(travel seconds), FULL features. NYC accuracy only.
  M1_transfer  log(relative factor = travel / dispatch-area median), TRANSFER features.
               This is the model the Bengaluru simulator uses.

Baselines
  B_area_hour  median travel time by dispatch area and hour (train period)
  B_linear     linear regression on the same features (one-hot categories)
  B_hour       (for the factor model) median factor by hour

Split by time: first 70% of calls = train (last 10% of it = early-stopping slice),
next 15% = calibration (conformal), last 15% = test (reported once).

Conformal: split conformal on the log scale, computed per group (Mondrian):
group = hour band (0-6, 6-12, 12-18, 18-24) x severity level. Interval = pred +/- q90.

Outputs
  models/m1_full.json, models/m1_transfer.json           XGBoost models
  models/travel_model_meta.json                           features, q90 per group, residuals
  results/tables/stage2_model_metrics.csv / .json         test metrics vs baselines
  results/tables/stage2_coverage_by_group.csv
  results/figures/stage2_*.png                            plots for report/PPT
"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression

from src.config import ROOT, load_base, path
from src.models.features import CATEGORICAL, FULL_FEATURES, TRANSFER_FEATURES, build_nyc_features

ALPHA = 0.10           # 90% intervals
SEED = 42
XGB_PARAMS = dict(n_estimators=2000, learning_rate=0.05, max_depth=6, min_child_weight=5, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", objective="reg:squarederror",
                  enable_categorical=True, early_stopping_rounds=50, random_state=SEED, n_jobs=-1)
RESIDUALS_PER_GROUP = 4000


def split_by_time(df):
    df = df.sort_values("incident_datetime").reset_index(drop=True)
    n = len(df)
    i_tr, i_cal = int(n * 0.70), int(n * 0.85)
    part = np.array(["train"] * i_tr + ["cal"] * (i_cal - i_tr) + ["test"] * (n - i_cal))
    i_es = int(i_tr * 0.90)
    part[i_es:i_tr] = "es"          # early-stopping slice, last 10% of the train period
    df["part"] = part
    return df


def fit_xgb(df, feats, target):
    tr, es = df[df["part"] == "train"], df[df["part"] == "es"]
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(tr[feats], tr[target], eval_set=[(es[feats], es[target])], verbose=False)
    return model


def conformal_q(residuals, alpha=ALPHA):
    """Finite-sample split-conformal quantile of |residual|."""
    r = np.sort(np.abs(residuals))
    n = len(r)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(r[k - 1])


def metrics_s(y_s, pred_s):
    err = pred_s - y_s
    return {"MAE_s": float(np.mean(np.abs(err))), "RMSE_s": float(np.sqrt(np.mean(err ** 2))),
            "MedAPE_pct": float(100 * np.median(np.abs(err) / y_s))}


def linear_baseline(df, feats, target):
    num = [f for f in feats if f not in CATEGORICAL]
    cat = [f for f in feats if f in CATEGORICAL]
    X = pd.get_dummies(df[num + cat], columns=cat, dummy_na=True).astype(float)
    tr = df["part"].isin(["train", "es"])
    lr = LinearRegression().fit(X[tr], df.loc[tr, target])
    return lr.predict(X)


def conformal(df, pred_col, target):
    """Per-group q90 from calibration rows; returns q dict, residual samples, test coverage table."""
    cal = df[df["part"] == "cal"]
    res = cal[target] - cal[pred_col]
    q = {"_all": conformal_q(res.values)}
    samples = {}
    rng = np.random.default_rng(SEED)
    for g, idx in cal.groupby("group").groups.items():
        r = res.loc[idx].values
        q[g] = conformal_q(r) if len(r) >= 50 else q["_all"]
        samples[g] = np.round(rng.choice(r, size=min(RESIDUALS_PER_GROUP, len(r)), replace=False), 5).tolist()
    test = df[df["part"] == "test"].copy()
    qq = test["group"].map(lambda g: q.get(g, q["_all"]))
    test["lo"], test["hi"] = test[pred_col] - qq, test[pred_col] + qq
    test["covered"] = (test[target] >= test["lo"]) & (test[target] <= test["hi"])
    return q, samples, test


def main():
    cfg = load_base()
    proc, models_dir = path(cfg, "processed_dir"), ROOT / "models"
    tables, figs = path(cfg, "results_dir") / "tables", path(cfg, "results_dir") / "figures"
    for d in (models_dir, tables, figs):
        d.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(proc / "nyc_ems_clean.parquet")
    raw = raw.dropna(subset=["initial_severity_level_code", "incident_dispatch_area", "borough"])
    df = split_by_time(raw)
    df = build_nyc_features(df, cfg["severity_map"], train_mask=df["part"].isin(["train", "es"]))
    spans = {p: [str(g["incident_datetime"].min()), str(g["incident_datetime"].max()), int(len(g))]
             for p, g in df.groupby("part", sort=False)}
    print("Time split:")
    for p, (a, b, n) in spans.items():
        print(f"  {p:<5} {a} -> {b}  ({n:,} rows)")

    # ---- models ----
    print("\nTraining M1_full ...")
    m_full = fit_xgb(df, FULL_FEATURES, "log_travel")
    df["p_full"] = m_full.predict(df[FULL_FEATURES])
    print(f"  best iteration {m_full.best_iteration}")
    print("Training M1_transfer ...")
    m_tr = fit_xgb(df, TRANSFER_FEATURES, "log_factor")
    df["p_tr"] = m_tr.predict(df[TRANSFER_FEATURES])
    print(f"  best iteration {m_tr.best_iteration}")

    # ---- baselines ----
    trn = df[df["part"].isin(["train", "es"])]
    med_area_hour = trn.groupby(["dispatch_area", "hour"], observed=True)["travel_s"].median()
    df["b_area_hour_s"] = [med_area_hour.get((a, h), np.nan) for a, h in zip(df["dispatch_area"], df["hour"])]
    df["b_area_hour_s"] = df["b_area_hour_s"].fillna(df["area_median_s"])
    df["b_linear_full"] = linear_baseline(df, FULL_FEATURES, "log_travel")
    med_hour_factor = trn.groupby("hour")["log_factor"].median()
    df["b_hour_factor"] = df["hour"].map(med_hour_factor)
    df["b_linear_tr"] = linear_baseline(df, TRANSFER_FEATURES, "log_factor")

    test = df[df["part"] == "test"]
    y = test["travel_s"].values
    am = test["area_median_s"].values
    rows = [
        {"model": "B_area_hour (median)", **metrics_s(y, test["b_area_hour_s"].values)},
        {"model": "B_linear (full features)", **metrics_s(y, np.exp(test["b_linear_full"].values))},
        {"model": "M1_full XGBoost", **metrics_s(y, np.exp(test["p_full"].values))},
        {"model": "B_hour factor x area median", **metrics_s(y, am * np.exp(test["b_hour_factor"].values))},
        {"model": "B_linear factor (transfer features)", **metrics_s(y, am * np.exp(test["b_linear_tr"].values))},
        {"model": "M1_transfer XGBoost x area median", **metrics_s(y, am * np.exp(test["p_tr"].values))},
    ]

    # ---- conformal ----
    q_full, _, t_full = conformal(df, "p_full", "log_travel")
    q_tr, samples_tr, t_tr = conformal(df, "p_tr", "log_factor")
    for r, tt, kind in ((rows[2], t_full, "full"), (rows[5], t_tr, "transfer")):
        if kind == "full":
            lo_s, hi_s = np.exp(tt["lo"]), np.exp(tt["hi"])
        else:
            lo_s, hi_s = tt["area_median_s"] * np.exp(tt["lo"]), tt["area_median_s"] * np.exp(tt["hi"])
        r["coverage90_pct"] = float(100 * tt["covered"].mean())
        r["mean_width_s"] = float(np.mean(hi_s - lo_s))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(tables / "stage2_model_metrics.csv", index=False)

    cov = (t_tr.groupby("group")["covered"].agg(["mean", "size"]).rename(columns={"mean": "coverage", "size": "n"}))
    cov["coverage_pct"] = 100 * cov.pop("coverage")
    cov_full = t_full.groupby("group")["covered"].mean() * 100
    cov["coverage_pct_full_model"] = cov_full
    cov["q90_log_transfer"] = [q_tr.get(g, q_tr["_all"]) for g in cov.index]
    cov.to_csv(tables / "stage2_coverage_by_group.csv")

    # ---- save models and meta ----
    m_full.save_model(models_dir / "m1_full.json")
    m_tr.save_model(models_dir / "m1_transfer.json")
    meta = {
        "transfer_features": TRANSFER_FEATURES,
        "alpha": ALPHA,
        "target": "log(travel_s / dispatch-area median travel_s), NYC",
        "q90_by_group": q_tr,
        "residuals_by_group": samples_tr,
        "group_definition": "hourband_sevlevel; hour bands 0-6,6-12,12-18,18-24; sev 0=critical,1=urgent,2=non_urgent",
        "split": spans,
        "nyc_travel_definition": "incident_travel_tm_seconds_qy = first_on_scene - first_assignment (checked: 100% of rows within 1 s)",
        "mean_factor_train": float(np.exp(trn["log_factor"]).mean()),
    }
    (models_dir / "travel_model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    summary = {"metrics": rows, "split": spans, "best_iteration": {"full": int(m_full.best_iteration), "transfer": int(m_tr.best_iteration)}}
    (tables / "stage2_model_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- figures ----
    s = test.sample(min(5000, len(test)), random_state=SEED)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(s["travel_s"] / 60, np.exp(s["p_full"]) / 60, s=3, alpha=0.3)
    ax.plot([0, 60], [0, 60], "r--", lw=1)
    ax.set(xlim=(0, 40), ylim=(0, 40), xlabel="actual travel (min)", ylabel="predicted (min)", title="M1_full on NYC test set")
    fig.tight_layout(); fig.savefig(figs / "stage2_pred_vs_actual.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(t_tr["log_factor"] - t_tr["p_tr"], bins=80)
    ax.set(xlabel="residual (log scale)", ylabel="calls", title="M1_transfer residuals, test set")
    fig.tight_layout(); fig.savefig(figs / "stage2_residuals.png", dpi=150); plt.close(fig)

    imp = pd.Series(m_full.feature_importances_, index=FULL_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot.barh(ax=ax); ax.set(title="M1_full feature importance (gain share)")
    fig.tight_layout(); fig.savefig(figs / "stage2_feature_importance.png", dpi=150); plt.close(fig)

    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print("\nTest-set metrics (seconds):")
        print(metrics.to_string(index=False))
        print("\nTransfer-model 90% interval coverage by group (hourband_sevlevel):")
        print(cov[["n", "coverage_pct", "coverage_pct_full_model"]].to_string())
    print(f"\nSaved models/ and {(tables / 'stage2_model_metrics.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
