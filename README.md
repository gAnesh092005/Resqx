# RESQ-X

**Risk-aware, hospital-aware ambulance dispatch decision support using Monte Carlo what-if simulation.**

Mini project, Department of Artificial Intelligence & Machine Learning, Bangalore Institute of Technology.

> **Simulation / research prototype.** RESQ-X is not connected to real ambulances, hospitals or patients.
> The road network is real (OpenStreetMap, Bengaluru); the ambulance fleet, hospital load and patients are simulated.
> It recommends; a human dispatcher decides.

## What it does

Dispatch usually sends the nearest free ambulance to the nearest hospital. That ignores how crowded each
emergency department is and how uncertain travel times are. For every emergency call, RESQ-X:

1. takes the 5 nearest free ambulances and every hospital;
2. simulates 300 possible futures for each ambulance–hospital pair (travel, scene time, hospital queue);
3. recommends the pair with the lowest risk-adjusted time to hospital handover
   (`(1 − β) · expected time + β · average of the worst 10%`);
4. explains the choice against the nearest option and flags low-confidence decisions.

The learned part is an **XGBoost travel-time model with conformal 90% intervals**, trained on NYC EMS data.
The decision itself is Monte Carlo simulation plus scoring.

## Data

| Source | Use | Access |
|---|---|---|
| [NYC EMS Incident Dispatch Data](https://data.cityofnewyork.us/Public-Safety/EMS-Incident-Dispatch-Data/76xm-jjuj) (FDNY, dataset `76xm-jjuj`) | Travel-time model; call timing, severity mix, scene times | Open (NYC Open Data Terms of Use apply) |
| [OpenStreetMap](https://www.openstreetmap.org) via OSMnx | Bengaluru road network, hospitals, fire stations | Open (ODbL, © OpenStreetMap contributors) |
| Synthetic (our assumptions, see `config/base.yaml`) | Ambulance fleet, hospital bays and walk-ins, patients, Bengaluru congestion | Generated |

Sample used: 411,613 NYC incidents from July–September 2026, 357,321 after cleaning. Severity follows FDNY's
definition: segments 1–3 = life-threatening (critical). NYC removes exact incident locations, so the model learns
travel-time *patterns* (hour, day, severity, system load), which are then applied to Bengaluru road times.

## Results (summary)

Travel-time model, NYC test set (16–30 Sep 2026, time-based split): XGBoost MAE 285.6 s vs 300.6 s for a
median-by-area-and-hour baseline; 90% interval coverage 90.3%.

RESQ-X (P4) vs nearest ambulance → nearest hospital (P1), 20 test seeds per scenario, paired by seed
(identical calls, traffic and hospital load). Mean time from call to hospital handover:

| Scenario | P1 Nearest (min) | P4 RESQ-X (min) | Difference | Seeds better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| S1 Normal | 80.1 | 74.5 | −5.6 | 16 / 4 | 0.002 |
| S2 Demand surge | 114.0 | 94.1 | −19.9 | 19 / 1 | < 0.001 |
| S3 Hospital overload | 86.4 | 82.6 | −3.8 | 15 / 5 | 0.014 |
| S4 Ambulance shortage | 122.2 | 115.2 | −7.1 | 14 / 6 | 0.017 |
| S5 Combined stress | 207.3 | 205.8 | −1.5 | 11 / 9 | 0.67 (not significant) |

Limitations, stated honestly:

- The gain comes from being **hospital-aware**. The CVaR risk term (β = 1.0, chosen on separate tuning seeds 101–105)
  did not beat expected-time-only scoring on the test seeds, and was worse under combined stress (+7.0 min, p = 0.02).
- Hospital capacity and load are synthetic. A sensitivity test shows the S1–S4 gain also holds with ±30% congestion,
  1.5× noisier traffic, and walk-in rates 30% higher or lower than RESQ-X assumes.
- The travel-time model is trained on NYC, not Bengaluru, so absolute Bengaluru times are approximate.
- Regret is per call and ignores knock-on effects; ambulances are re-dispatched only after returning to base.

Full tables: `results/tables/` (e.g. `stage3_paired.csv`, `stage3_sensitivity.csv`). Figures: `results/figures/`.
Related work (34 papers with links and summaries): `RESQ-X_Literature_Review.html`.

## Project structure

```
config/              base.yaml (all parameters and assumptions), scenarios.yaml (S1–S5)
src/data/            NYC download and cleaning
src/geo/             Bengaluru road graph, hospitals, bases, travel-time tables
src/models/          features, XGBoost training, conformal intervals, predictor
src/sim/             SimPy simulator, call generator, hospital queue, world
src/policies/        P1 nearest, P2 ML-ETA, P3 expected-only, P4 RESQ-X, P5 hindsight oracle
src/metrics/         per-call log, summary metrics, regret
src/experiments/     scenario × seed × policy runner, paired tests
src/api/             FastAPI backend (runs the real engine)
src/viz/             route geometry for the map
web/                 Next.js + deck.gl dashboard
run_stage1.py        data + map + baseline simulation
run_stage2.py        travel-time model training + simulation with the learned model
run_stage3.py        RESQ-X experiments, tuning, sensitivity test
start_demo.ps1       starts API + dashboard and opens the browser
data/processed/      cleaned data, road graph, facilities (data/raw/ is not in the repo)
models/              trained XGBoost models and calibration residuals
```

## Setup

Requirements: Python 3.13 (tested on Windows 10/11), Node.js 24, about 8 GB RAM. No GPU needed.

```powershell
git clone https://github.com/gAnesh092005/Resqx.git
cd Resqx
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd web; npm install; npm run build; cd ..
```

The processed data, road graph and trained models are included, so you can run the experiments and the dashboard
directly. To rebuild everything from scratch (downloads the NYC sample, about 90 MB, and the OSM road graph):

```powershell
python run_stage1.py --prepare --refresh
python run_stage2.py --train
```

## Run

```powershell
# Experiments (results go to results/tables and results/figures)
python run_stage1.py --scenario all --seeds 20     # nearest-ambulance baseline
python run_stage2.py --scenario all --seeds 20     # with the learned travel-time model
python run_stage3.py --tune                        # beta sweep on tuning seeds 101-105
python run_stage3.py --tune-flags                  # low-confidence flag rule on tuning seeds
python run_stage3.py --scenario all --seeds 20     # final comparison of all 5 policies
python run_stage3.py --sensitivity --seeds 10      # robustness to wrong assumptions

# Dashboard
powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
```

Or start the two servers yourself:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000   # API docs: http://127.0.0.1:8000/docs
cd web; npm run start -- -p 3000                                                       # http://localhost:3000
```

After rebuilding the frontend (`npm run build`), restart the web server.
The dashboard works offline: the map is drawn from the cached road graph, not from internet map tiles.

## Tech stack

Python (pandas, NumPy, SciPy, scikit-learn, XGBoost, OSMnx, NetworkX, GeoPandas, SimPy), FastAPI, Next.js 16,
React 19, TypeScript, deck.gl.

## Command
powershell -ExecutionPolicy Bypass -File .\start_demo.ps1

## Author

Ganesh P V
