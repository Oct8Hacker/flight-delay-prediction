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
pip install -e ".[dev]"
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

## Reproduce (filled in as tasks land)

```bash
python scripts/download_data.py                     # Task 1, BTS flight data
python scripts/download_data.py --source airports   # Task 2, airport time-zone lookup
python scripts/build_dataset.py                     # Task 3, 10
python scripts/download_data.py --source weather    # After Task 3 writes configs/airports_top30.txt
python scripts/tune.py --checkpoint 6 --all
python scripts/run_cv.py --checkpoint 6
python scripts/run_test.py           # runs ONCE
python scripts/run_analysis.py
python scripts/make_tables.py
```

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
