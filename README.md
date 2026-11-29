# Will This Flight Leave Late? — Flight Departure Delay Prediction

Predict whether a US flight leaves the gate **≥ 15 minutes late**, using only information available at a
checkpoint **T** before scheduled departure (T = 6 h and T = 1 h), and measure how much of the delay is
predictable from which kind of information (schedule, history, airport congestion, weather, aircraft rotation).

- **Data:** BTS Reporting Carrier On-Time Performance (Jan 2023 – Jun 2024, public domain) + airport METAR
  observations from the Iowa Environmental Mesonet ASOS archive. Download dates are in [`data/MANIFEST.md`](data/MANIFEST.md).
- **Protocol:** time-only splits, rolling-origin validation (Jan–Apr 2024), 1-day gap, test period
  2024-05-02 → 2024-06-30 used once. Every feature is computed from events with timestamp ≤ T and checked by leak tests.
- **Models:** majority baseline, Decision Tree, Random Forest, PCA + Logistic Regression vs. no PCA, AdaBoost,
  Gradient Boosting, XGBoost, LightGBM, CatBoost.
- **Design & plan:** [`docs/superpowers/specs`](docs/superpowers/specs) · [`docs/superpowers/plans`](docs/superpowers/plans) · brief in [`docs/brief`](docs/brief).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,ui]"
pytest -q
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

## Reproduce (filled in as tasks land)

```bash
python scripts/download_data.py                     # Task 1, BTS flight data
python scripts/download_data.py --source airports   # Task 2, airport time-zone lookup
python scripts/build_dataset.py                     # Task 3, 10
python scripts/download_data.py --source weather    # After Task 3 writes configs/airports_top30.txt
python scripts/build_dataset.py --stage features --checkpoint 12 --checkpoint 6 --checkpoint 3 --checkpoint 1 --checkpoint 0.5
python scripts/tune.py --checkpoint 6 --all
python scripts/tune.py --checkpoint 1 --all
python scripts/run_cv.py --checkpoint 6
python scripts/run_cv.py --checkpoint 1
python scripts/run_analysis.py
python scripts/run_test.py           # runs ONCE
python scripts/make_tables.py
```

The development analyses write fold-and-seed scores, mean and standard deviation tables,
and ROC-AUC and PR-AUC figures to `reports/analysis/`. The feature ladder fixes model settings
within each benchmark checkpoint as it adds G1 through G5 for every applicable model.
By default, the lead-time curve shows the model with the highest mean 6h development CV
PR-AUC. It uses that model's 6h tuned settings and the same development flights at all five
horizons. To plot every model, use `--analysis time-curve --all-models --output-dir reports/analysis-all-models`.
Use `--model` to select specific models or `--analysis ladder` to run only the ladder.
The command checks the requested feature tables and tuned settings before starting any fits.

### Flight delay dashboard

Install the UI extra, then launch the local Streamlit dashboard from the repository root.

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

### Flights and schedule outputs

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
