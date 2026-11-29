# Will This Flight Leave Late? — Flight Departure Delay Prediction

Predict whether a US flight leaves the gate **≥ 15 minutes late**, using only information available at a
checkpoint **T** before its scheduled departure (**T − 6 h** and **T − 1 h**), and measure how much of the delay is
predictable from which kind of information: schedule, history, airport congestion, weather and the aircraft's
previous flight.

- **Data:** 10.3 M flights from the BTS Reporting Carrier On-Time Performance table (Jan 2023 – Jun 2024) and
  airport METAR observations from the Iowa Environmental Mesonet ASOS archive. Download dates and SHA-256 hashes
  are in [`data/MANIFEST.md`](data/MANIFEST.md). Targets: 6.6 M departures from the 30 busiest airports.
- **Leak-safe by construction:** every feature carries an as-of timestamp that must be ≤ T, and a corruption
  test scrambles everything after T and checks that no feature changes.
- **Protocol:** time-only splits; rolling-origin validation on Jan–Apr 2024 (4 folds × 3 seeds) with a 1-day gap;
  test period **2024-05-02 → 2024-06-30** (768,541 flights) scored **once**, under a lock.
- **Models:** majority and historical-rate baselines, Decision Tree, Random Forest, Logistic Regression with and
  without PCA, AdaBoost, sklearn Gradient Boosting, XGBoost, LightGBM, CatBoost.
- **Design & plan:** [`docs/superpowers/specs`](docs/superpowers/specs) · [`docs/superpowers/plans`](docs/superpowers/plans) ·
  brief in [`docs/brief`](docs/brief) · report sections in [`docs/report`](docs/report).

## Results

### Development CV (mean over 4 folds × 3 seeds)

| Model | T−6h ROC-AUC | T−6h PR-AUC | T−1h ROC-AUC | T−1h PR-AUC |
|---|---|---|---|---|
| **CatBoost** | **0.758** | **0.527** | **0.849** | **0.723** |
| LightGBM | 0.755 | 0.523 | 0.847 | 0.720 |
| XGBoost | 0.754 | 0.519 | 0.846 | 0.718 |
| sklearn Gradient Boosting | 0.754 | 0.518 | 0.843 | 0.712 |
| Random Forest | 0.753 | 0.515 | 0.844 | 0.713 |
| AdaBoost | 0.729 | 0.477 | 0.826 | 0.677 |
| Decision Tree | 0.719 | 0.471 | 0.827 | 0.686 |
| Logistic Regression | 0.726 | 0.455 | 0.830 | 0.671 |
| PCA + Logistic Regression | 0.724 | 0.452 | 0.823 | 0.661 |
| Historical late rate | 0.664 | 0.330 | 0.664 | 0.331 |
| Majority | 0.500 | 0.209 | 0.500 | 0.209 |

- **One hour makes a large difference:** every feature-based model gains about +0.09 ROC-AUC and +0.20 PR-AUC
  from T−6h to T−1h, mostly because the aircraft's previous flight has usually departed by then.
- The five tree ensembles are within ~0.005 ROC-AUC of each other (inside their seed/fold spread); CatBoost leads
  on mean PR-AUC at both checkpoints and is the model explained with SHAP.
- PCA slightly lowers Logistic Regression at both checkpoints.

Full table with standard deviations, Brier score and delay-minutes captured: `python scripts/make_tables.py`
→ `reports/tables/results_cv.{csv,md,tex}`.

### Test period (scored once)

768,541 flights from 2 May to 30 Jun 2024, never used for any decision; mean over 3 seeds (seed std ≤ 0.002).
27.7% of test flights left late, against 20.9% in the validation months.

| Model | T−6h ROC-AUC | T−6h PR-AUC | T−1h ROC-AUC | T−1h PR-AUC |
|---|---|---|---|---|
| **CatBoost** | **0.761** | **0.602** | **0.858** | **0.788** |
| LightGBM | 0.758 | 0.600 | 0.857 | 0.787 |
| XGBoost | 0.756 | 0.595 | 0.855 | 0.784 |
| sklearn Gradient Boosting | 0.757 | 0.594 | 0.854 | 0.782 |
| Random Forest | 0.756 | 0.591 | 0.853 | 0.780 |
| AdaBoost | 0.734 | 0.557 | 0.835 | 0.748 |
| Decision Tree | 0.731 | 0.556 | 0.838 | 0.758 |
| Logistic Regression | 0.730 | 0.537 | 0.837 | 0.740 |
| PCA + Logistic Regression | 0.729 | 0.534 | 0.830 | 0.730 |
| Historical late rate | 0.686 | 0.436 | 0.686 | 0.436 |
| Majority | 0.500 | 0.277 | 0.500 | 0.277 |

- **The validation winner stayed on top:** CatBoost, picked on validation before the test was opened, is best
  on ROC-AUC, PR-AUC and Brier at both checkpoints. The rest of the ranking is broadly similar to CV, with small
  swaps between close models (e.g. Logistic Regression and Decision Tree at T−1h).
- **Test scores are close to CV:** test ROC-AUC is 0.002–0.012 above the CV mean for every learned model
  (0.022 for the historical-rate baseline), so there is no sign of a drop on unseen data. PR-AUC is higher on test,
  partly because more flights were late (the majority baseline rises from 0.209 to 0.277); these numbers do not
  separate that from other differences between the periods.
- **Delay minutes:** the 10% of flights CatBoost flags as riskiest hold 33% of all delay minutes at T−6h and
  45% at T−1h (10% for random flagging).
- **What drives it (SHAP):** at T−6h, the carrier/airport/hour late rate (G2), the inbound slack (time from the
  incoming aircraft's earliest arrival known at T to departure, G5) and overdue departures (G3) lead; at T−1h the
  previous flight's status dominates (G5: inbound slack, whether it has arrived, its arrival delay).
- **Calibration:** probabilities run slightly low on the test period (e.g. predicted 25% → observed 29% at T−6h),
  because the summer late rate is higher than in training.

Full tables with std, Brier and DMC@10: `reports/tables/results_test.{csv,md,tex}`; calibration, per-slice results
and SHAP: `reports/test/`.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,ui]"
pytest -q
```

## Reproduce

Run from the repository root, in this order. Raw data, interim tables and feature files are git-ignored.

```bash
# 1. Data
python scripts/download_data.py                      # BTS monthly archives (recorded in data/MANIFEST.md)
python scripts/download_data.py --source airports    # airport coordinates -> time zones
python scripts/build_dataset.py --stage clean        # flights.parquet, schedule.parquet, configs/airports_top30.txt
python scripts/download_data.py --source weather     # IEM ASOS for the 30 target airports

# 2. Features (one table per checkpoint; the extra checkpoints feed the lead-time curve)
python scripts/build_dataset.py --stage features --checkpoint 12 --checkpoint 6 --checkpoint 3 --checkpoint 1 --checkpoint 0.5

# 3. Tune + CV on development folds (repeat for --checkpoint 1)
python scripts/tune.py   --checkpoint 6 --all
python scripts/run_cv.py --checkpoint 6 --all

# 4. Development analyses: feature ladder, lead-time curve, deliberate leak
python scripts/run_analysis.py
python scripts/run_leak_canary.py

# 5. The one-time test run (already done), then the results tables
python scripts/run_test.py        # was run ONCE from 7b75d1a; refuses to run again on this checkout
python scripts/make_tables.py     # regenerates results_cv / results_test from the committed outputs
```

This repository ships the completed test run: `reports/test/LOCK` (status `complete`), `test_metrics.csv` and
the test analyses. `run_test.py` therefore refuses to run on a checkout, by design. To rebuild the tables, run
only `make_tables.py`; it reads `cv_raw.csv`, `test_metrics.csv` and the LOCK and does not score the test period
again.

Settings that keep the run laptop-sized live in [`configs/default.yaml`](configs/default.yaml): every fit trains on
at most **200,000** week-stratified rows, tuning uses a 5% sample with 10 Optuna trials (5 random, then TPE). Tuning trials
score the validation flights inside that 5% sample; the final CV scores every validation flight and the test run
every test flight.

**Splitting training across machines.** `tune.py` and `run_cv.py` accept `--model` (repeatable), so each person
can run a subset of models on the same commit and the same feature files (check their SHA-256). Put each person's
`cv_raw.csv` and `<model>_T<h>h.json` files in `handoffs/<name>/` and combine them:

```bash
python scripts/combine_cv.py handoffs/om handoffs/taneesh handoffs/tanuj handoffs/hrishabh handoffs/aryan
```

It refuses gaps, duplicate or extra runs, and settings files that do not match their own CV rows, and writes
nothing unless every check passes.

The development analyses write fold-and-seed scores, mean and standard deviation tables,
and ROC-AUC and PR-AUC figures to `reports/analysis/`. The feature ladder fixes model settings
within each benchmark checkpoint as it adds G1 through G5 for every applicable model.

Download the archive for the 12h, 3h and 30-minute checkpoints and verify it against
the SHA-256 on the release page. [Lead-time feature tables](https://github.com/Oct8Hacker/flight-delay-prediction/releases/tag/lead-time-features-2026-11-30)

Extract the archive into `data/processed/` alongside the existing 6h and 1h tables,
then run `python scripts/run_analysis.py --analysis time-curve`.

By default, the lead-time curve shows the model with the highest mean 6h development CV
PR-AUC. It uses that model's 6h tuned settings and the same development flights at all five
horizons. To plot every model, use `--analysis time-curve --all-models --output-dir reports/analysis-all-models`.
Use `--model` to select specific models or `--analysis ladder` to run only the ladder.
The command checks the requested feature tables and tuned settings before starting any fits.

## Dashboard

A local Streamlit app to explore single test flights (predicted delay chance at 6 h and 1 h for every model, next to the observed outcome) and the calibration, feature-ladder and lead-time results. Install the UI extra, then launch it from the repository root and open http://localhost:8501.

```bash
python -m pip install -e ".[ui]"
python -m streamlit run scripts/flight_delay_app.py
```

To demo the flight picker before the final holdout run, build the 6h and 1h feature
tables and run `python scripts/build_ui_demo.py`. It fits logistic regression and
LightGBM on a sample of training flights from the last development fold and saves
predictions for later validation flights at both checkpoints. The dashboard labels
these results **Development preview**. It also shows the feature ladder and lead-time
reports from `scripts/run_analysis.py` when they are available. After the final-run
lock records completion, the dashboard reads the holdout predictions and calibration
from `reports/test/`. Keep the matching 6h and 1h feature tables in `data/processed/`
so it can look up the carrier, destination, and airport congestion by flight ID.

## Repository layout

```
configs/            default.yaml (every protocol constant), airports_top30.txt, tuned/ (22 settings files)
data/MANIFEST.md    source URLs, download times, SHA-256 (data itself is git-ignored)
src/flightdelay/    data/ (download, airports, weather), clean.py, features/ (G1–G5, leak checks, build),
                    audit.py, split.py, models/ (registry, search spaces), evaluate.py, benchmark.py,
                    test_run.py (one-time test), tables.py, analysis/ (calibration, slices, SHAP, ladder, ...)
scripts/            command-line entry points (see Reproduce)
notebooks/          01_eda.ipynb (development data only)
reports/            tables/ (cleaning report, column audit, CV and test results), figures/, test/
docs/               brief, design spec, plan, report sections
tests/              leak, split, model, combine and end-to-end tests (pytest)
```

## Team workflow

Each task in the plan has a builder and a reviewer. Work on a branch named after the feature it adds, `feature/<what-it-adds>` (e.g. `feature/time-split`, `feature/g1-schedule-features`, `feature/bts-download`, `feature/boosting-models`) — never `task-NN`, open a PR to `main`,
and merge only after the assigned reviewer approves and CI (`pytest`) is green. Until the real data is downloaded,
develop against the shared synthetic data in `tests/fixtures/synthetic.py`.

| Member | Feature group | Other tasks | Reviewer |
|---|---|---|---|
| Aryan | G1 Schedule | repo, split, test run, results | Tanuj |
| Tanuj | G4 Weather | data download, cleaning, EDA | Hrishabh |
| Hrishabh | G5 Rotation | dataset build, column audit, leak test | Aryan |
| Om | G2 History | DT / RF / PCA, metrics, CV, tuning | Taneesh |
| Taneesh | G3 Congestion | boosting models, extra analyses | Om |

## Making your feature builder pass the build

The dataset build (`flightdelay.features.build`) refuses any group that breaks the rules below. The leak checks and the audit land with the leak-check and column-audit PRs (#7, #8).

**The rules**
- **Signature and prefix.** Use the plan's signature, e.g. `build_g3_congestion(targets, schedule, T, window_h=3)`. Return a DataFrame aligned to `targets.index`. Every column starts with your group's prefix (`g3_…`), because the models select features by `^g[1-5]_`.
- **One `asof__` column per feature.** Next to `g3_x`, return `asof__g3_x` (tz-aware UTC): the latest event time the value depends on, e.g. the actual departure you read. It must be ≤ T.
  - Use NaT only where the value is NaN.
  - If a value relies on something *not* having happened by T ("not departed yet"), stamp it with T.
- **Schedule-only features** (timetable, calendar, route) are stamped with `known_in_advance(targets.index)`.
- **Other flights count only if they *actually* happened by T** (`actual_dep_utc <= T`), not if they were *scheduled* by T. Never read `diverted` or `cancelled`: BTS gives them no timestamp.
- **Count or choose flights from the raw schedule**, never from the cleaned flights table. The cleaned table has the cancelled flights removed, and a flight that hasn't departed by T may still be cancelled, so even a count of *scheduled* departures there leaks cancellations. The build passes the raw schedule (`data/interim/schedule.parquet`, cancelled flights included) to congestion and rotation, and the corruption check drops and adds cleaned rows after T to catch a builder that counts the wrong table.
- **Audit rows.** Define `GX_AUDIT_ROWS` in your module: `(column, source, audit_type, justification)` tuples, with `audit_type` one of `known-in-advance`, `observed-by-T`, `static` or `outcome-like`. Then run `python -m flightdelay.audit` and commit `reports/tables/column_audit.*`.

**Example.** Illustrative example only, not the real G3 design; Taneesh owns G3. It's kept simple and slow on purpose:
```python
import pandas as pd
from flightdelay.features.leak import asof_col, known_in_advance

def build_g3_congestion(targets, schedule, T, window_h=3):
    """Simple and slow on purpose: vectorise (e.g. np.searchsorted) for the real data.
    ``schedule`` is the raw schedule (the build passes ``i.schedule``), cancelled flights included."""
    out = pd.DataFrame(index=targets.index)
    w = pd.Timedelta(hours=window_h)
    deps, sched = [], []
    for i, origin in targets["origin"].items():
        here = schedule[schedule["origin"] == origin]
        # observed-by-T: only departures that ACTUALLY happened by T
        deps.append(here["actual_dep_utc"].between(T[i] - w, T[i], inclusive="right").sum())
        # known-in-advance: the timetable for the next hour is published long before T
        sched.append(here["sched_dep_utc"].between(T[i], T[i] + pd.Timedelta(hours=1)).sum())
    out["g3_deps_last3h"], out[asof_col("g3_deps_last3h")] = deps, T  # a count "as of T"
    out["g3_sched_next1h"] = sched
    out[asof_col("g3_sched_next1h")] = known_in_advance(targets.index)
    return out

G3_AUDIT_ROWS = [
    ("g3_deps_last3h", "BTS actual departures", "observed-by-T", "Departures with actual time in (T-3h, T]."),
    ("g3_sched_next1h", "BTS raw schedule", "known-in-advance",
     "Scheduled departures in (T, T+1h], cancelled flights included."),
]
```

**Run the leak checks locally.** Put them in your tests and run them at every checkpoint in the config (12, 6, 3, 1 and 0.5 h). The corruption check rebuilds once per checked target, so use a small set of targets. When the events table is the raw schedule, pass `rows_known_in_advance=True`: its rows are known in advance, so the check scrambles only their outcomes:
```python
import pandas as pd
from flightdelay.features.leak import FLIGHT_OUTCOMES, assert_asof_before_T, assert_no_future_dependence
from tests.fixtures.synthetic import _AIRPORTS, make_synthetic_flights

schedule = make_synthetic_flights()  # stands in for the raw schedule in these tests
targets = schedule.sample(100, random_state=0)
for h in (12, 6, 3, 1, 0.5):
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=h)
    assert_asof_before_T(build_g3_congestion(targets, schedule, T), T)             # stamps <= T
    assert_no_future_dependence(build_g3_congestion, targets, schedule, T,         # future scrambled,
                                FLIGHT_OUTCOMES, sample=20, tz=_AIRPORTS,          # features unchanged
                                rows_known_in_advance=True)
```
If you pass the cleaned flights instead (no flag), the check also drops and adds rows after T, and a count like `g3_sched_next1h` fails. For weather, pass the weather table as the events and use `WEATHER_OUTCOMES`. If your builder takes extra arguments, wrap it with `functools.partial`. The example above passes both checks in about 15 s.

## Data tables: flights and raw schedule

`python scripts/build_dataset.py --stage clean` writes both `data/interim/flights.parquet`
and `data/interim/schedule.parquet` in monthly batches. The schedule includes cancelled and
diverted legs and flights without observed departure times. Its columns are `flight_id`,
`fl_date`, `carrier`, `tail`, `flight_num`, `origin`, `dest`, `sched_dep_utc`, `sched_arr_utc`,
`actual_dep_utc`, `actual_arr_utc`, `cancelled`, and `diverted`. Both files use the same
`flight_id` for a BTS source row in the selected, chronologically ordered archives. Use the ID
as a join key. Filtering can leave gaps in either file. The cleaning report counts schedule
rows separately and records exclusions for unresolvable origin time zones, invalid scheduled
departures, and invalid flight numbers.

G3 congestion and G5 rotation should use the schedule for candidate legs, including eventual
cancellations. At checkpoint `T`, use actual departure or arrival events only if their timestamps
are at or before `T`. The final cancellation and diversion flags describe outcomes without
observation timestamps. Departure times come from signed BTS delays. If only a local clock time
is reported, the actual timestamp stays missing because a clock alone cannot resolve the date.
The schedule records a diverted flight's actual arrival only when BTS reports that it reached
its scheduled destination with a corresponding arrival delay. Unreported times and aircraft tails
remain missing.
