# Design: Flight Departure Delay Prediction (BTS + NOAA)

> Status: APPROVED by owner 2026-11-27. Next step after approval: superpowers:writing-plans turns it into a day-by-day,
> agent-executable task plan (4-day deadline, full scope). Once approved, this is copied to
> `docs/superpowers/specs/2026-11-27-flight-delay-design.md` in the repo and
> turned into a step-by-step implementation plan (superpowers:writing-plans).
> Items marked **[Claude's call]** were not decided by the team. Push back on any of them.

## 1. Intent and why
- Course project (brief: `Topic2_Flight_Departure_Delay_Prediction.pdf`, 20 marks), built by a **team of 5**.
  The brief says teams of 3–4, so confirm with the instructor.
- The owner's main goal is a **strong resume project**. That means it should be clearly leak-free and
  reproducible, use real-scale data, and contain analysis that says something new, not just a
  leaderboard of models.
- Marking signals: extra analysis is worth 6/20. The viva is 5/20 and individual, so every member
  must be able to explain the pipeline. The brief says "a well-defended result matters more than a high score".

## 2. Goals / non-goals / anti-goals
**Goals**
- Binary label LATE = (actual gate departure − scheduled departure) ≥ 15 min.
- Predictions at checkpoint T, using only information available at T, run at **two checkpoints: T = sched − 6h and T = sched − 1h** **[Claude's call]**.
  6h is roughly "the night before / morning of" planning. 1h is "at the gate", when the inbound aircraft's status is known.
  The gap between the two shows how much signal arrives late.
- Full required benchmark (DT, RF, PCA vs no-PCA, AdaBoost, sklearn GB, XGBoost, LightGBM, CatBoost)
  plus majority baseline, all under one protocol, ROC-AUC and PR-AUC reported as mean ± std over folds × seeds.
- One reproducible pipeline: raw download → features → CV → test → results table and figures, all from the CLI.

**Non-goals**: real-time serving or a web app, deep learning, predicting arrival delay or minutes of delay, the full US network as prediction targets.

**Anti-goals (failure even if it "works")**
- Any leakage: a feature using information after T, or statistics fitted on future or test data.
- Touching the test period more than once.
- Code too clever for a teammate to explain in the viva.

## 3. Data
| Source | What | Licence |
|---|---|---|
| BTS "Reporting Carrier On-Time Performance (1987–present)", transtats.bts.gov, monthly CSV zips | schedule, actual dep/arr times, tail number, carrier, route, cancel/divert flags | US Gov public domain |
| Airport METAR/ASOS observations (NOAA/NWS/FAA reports), downloaded from the Iowa Environmental Mesonet ASOS archive (mesonet.agron.iastate.edu), UTC timestamps **[Claude's call: same NOAA/FAA observations, far easier to fetch than raw ISD]** | temp, wind, gust, visibility, ceiling, precipitation, present weather, observation time | Underlying data US Gov public domain; IEM distributes freely (cite IEM) |
| OurAirports `airports.csv` + IANA tz per airport (e.g. `timezonefinder` from lat/lon) | airport → timezone, airport → weather station mapping | Public domain |

- **Window [Claude's call]:** Jan 2023 – Jun 2024 (18 months, so every season is seen once before the test period).
- **Prediction targets:** flights departing from the **top 30 US airports by departure count**.
  Download **all** BTS flights in the window, because an aircraft's previous leg often starts outside the top 30.
  Rotation and congestion features are built on the full network, and only the targets are filtered.
- Record the download date for every file in `data/MANIFEST.md` (the brief requires it).

## 4. Cleaning and time handling (the part that makes it leak-safe)
- **Everything goes to UTC.** BTS times are local `hhmm` strings. Convert using the airport tz. Handle `2400`,
  and use signed BTS delays to reconstruct actual times across midnight.
- `flights.parquet` excludes cancelled flights (brief). It keeps diverted flights because they left the gate and have a valid label.
  Not cancelled but missing actual dep time: dropped, with the count logged.
- `schedule.parquet` retains scheduled legs, including cancelled flights, for G3 and G5. It shares
  source-row `flight_id` values with `flights.parquet` and rejects duplicate carrier, flight number,
  local flight date, and origin keys.
- Reconstruct actual UTC events only when BTS supplies the information needed to timestamp them.
  A cancelled leg with a recorded signed departure delay retains its actual UTC departure in
  the schedule. Use an actual event at checkpoint **T** only if its timestamp is at or before **T**.
  Final cancellation and diversion flags have no observation timestamp and are outcome-like.
- The schedule records a diverted arrival at its scheduled destination only when
  `DivReachedDest` confirms arrival and `DivArrDelay` supplies an offset. Both fields are required
  in the BTS CSV. `flights.parquet` leaves actual arrival missing for every diverted flight.
- Duplicate or odd rows are logged in a cleaning report table (used in the report's EDA section).

## 5. The checkpoint rule, made mechanical
Every derived feature carries an "as-of" time, and the feature builder only reads rows whose
**event timestamp ≤ T**. Automated tests check this (§9).

**Feature groups** (each one is also an ablation unit for the analysis):
| Group | Examples | Type in column audit |
|---|---|---|
| G1 Schedule | hour of day, day of week, month, holiday proximity, carrier, origin, dest, distance, scheduled block time | known-in-advance |
| G2 History | carrier/route/origin-hour late rate computed from flights **up to the previous day** (expanding, smoothed) | observed-by-T |
| G3 Congestion | at origin in [T−3h, T]: # departures, % late, mean dep delay of flights that had departed by T. Scheduled departures in the next hours (known in advance) | observed-by-T / known |
| G4 Weather | latest METAR at origin with obs time ≤ T (and ≤ 3h old): wind, gusts, visibility, ceiling, precip, temp; missing flag | observed-by-T |
| G5 Rotation | same tail number's previous leg: scheduled turnaround, has it departed by T, its dep delay if known, its arrival if known by T, delay of the leg before that | observed-by-T |
- G5 is strong at T−1h and mostly empty at T−6h. That contrast is a headline result, not a bug.
- Excluded as outcome-like: this flight's actual dep/arr, taxi, wheels, delay-cause columns, diverted flag, `DepDel15`/`ArrDel15`, etc. All of them get rows in the **column audit table**.

## 6. Split and validation protocol
- **Test period [Claude's call]:** 2024-05-02 → 2024-06-30 (~2 months). Development data ends 2024-04-30, and
  2024-05-01 is the gap day. Two months gives enough flights for stable AUCs and covers the start of summer peak.
  Report the exact start date and test flight count.
- **Validation:** rolling origin with 4 folds. Each fold validates on one month (Jan, Feb, Mar, Apr 2024) and trains
  on everything before it (from Jan 2023), with a 1-day gap.
- **Seeds:** 3 per model, so ROC-AUC and PR-AUC are reported as mean ± std over 4 folds × 3 seeds.
- Every fitted step (imputer, scaler, encoder, PCA) is inside an sklearn `Pipeline`, fit per fold on training data only.
- Final: refit on all development data, then run the test set **once** via a single command that writes results and refuses to re-run unless forced.
- **What runs on test [Claude's call]:** the ladder, the time-to-departure curve, the leakage canary, tuning and every
  exploratory analysis run on the **validation folds**. The single `run_test` command produces a fixed, pre-declared set:
  the results table (all models × metrics × both checkpoints), calibration, weekly drift, slices and SHAP for the best model.
  Nothing is added to the test run afterwards.
- **Test-period history [Claude's call]:** test-flight features may use outcomes of *earlier* flights (including earlier
  test flights) when their event time is ≤ T, because a real system would have seen them. This covers raw observations
  (G3, G5) and G2's expanding late rates, which are computed from flights up to the previous day. Fitted transforms
  (scalers, encoders, PCA, imputers, model weights) are fitted on development data only. Viva line: "history is observed
  data, not a statistic fitted on the test set". The alternative (G2 frozen at end of development) is reported as a
  sensitivity check on validation.

## 7. Models and tuning
- Baseline: majority class (`DummyClassifier`), plus a "historical late-rate only" heuristic as a stronger reference **[Claude's call]**.
- Decision Tree: tune `max_depth`, `min_samples_leaf`, and `ccp_alpha` via the cost-complexity pruning path. Show the depth/alpha vs validation curve as the justification.
- Random Forest, AdaBoost, sklearn `HistGradientBoosting`/`GradientBoosting`, XGBoost, LightGBM, CatBoost (native categoricals).
- PCA: one-hot + scaled features → PCA → Logistic Regression, compared with the same LR without PCA. Includes an explained-variance curve and AUC vs n_components.
- Tuning **[Claude's call]:** Optuna with the same trial budget per model, objective = mean validation PR-AUC across folds.
  Tune on a time-stratified subsample if a full run is too slow on laptops. The final reported CV uses the full data.
- Class imbalance (~20% late): no resampling and no class weighting (kept out of tuning so predicted probabilities stay calibrated for the Brier score). Metrics are threshold-free.

## 8. Extra analysis (the 6-mark, resume-defining part)
1. **Information ladder:** add G1 → G2 → G3 → G4 → G5 cumulatively and measure PR-AUC at both checkpoints. This answers "how much delay is predictable from which kind of information".
2. **Signal-vs-time-to-departure curve:** best model at T = 12h, 6h, 3h, 1h, 30min.
3. **Novel metric:** "delay-minutes captured @ k%": the share of total late minutes contained in the top-k% flagged flights. A false negative on a 3h delay costs more than one on a 16-min delay.
4. **Calibration:** reliability diagrams and Brier score. Do predicted probabilities mean anything?
5. **Leakage canary:** deliberately add one leaky feature (e.g. the previous leg's arrival delay without the ≤T check) and show the inflated score. This shows the leak checks matter.
6. **Drift and error slices:** test performance by week, airport, hour, and weather condition. SHAP for the best model.

## 9. Engineering
- **Stack [Claude's call]:** Python 3.11, pandas + pyarrow (Parquet), scikit-learn, xgboost, lightgbm, catboost, optuna, shap, matplotlib.
  Config in a YAML file. `pytest` for leak tests. Laptop-sized (16 GB RAM) target, achieved by keeping columns minimal and using compact dtypes.
- **Repo layout:** `data/` (raw, interim, processed; git-ignored), `src/flightdelay/` (download, clean, features/, split, models/, evaluate), `configs/`, `scripts/` (CLI entry points), `tests/`, `notebooks/` (EDA only), `reports/` (figures, results table, PDF).
- **Leak tests:** for sampled flights, recompute each feature from raw data filtered to event time ≤ T and assert equality. Also assert no train/val/test date overlap and that the gap day is respected.
- Results table auto-generated (CSV + Markdown/LaTeX) for every model × metric × checkpoint.
- Git + GitHub from day 1, with a short README showing how to reproduce.

## 10. Execution constraints (decided by owner, 2026-11-27)
- **Deadline: about 4 days (around 2026-12-01). Scope stays as designed. The owner explicitly declined cuts.**
- **All code is written by AI agents (Claude Code).** The 5 team members' job is to run the pipeline, review its
  outputs, write the report and prepare for the viva. The code must stay readable, with docstrings explaining
  *why* each leak-safety rule exists, so it can be explained in the viva.
- Team of 5: **Aryan (owner), Tanuj, Hrishabh, Om, Taneesh** (the brief says 3–4; the owner will confirm with the instructor).
  Aryan creates the GitHub repo and adds the others as collaborators.
- Compute mitigations, so the full scope fits on laptops in 4 days **[Claude's call]**:
  - Optuna tuning runs on a time-stratified ~10–20% sample with a fixed small trial budget per model.
  - sklearn `GradientBoostingClassifier` and `AdaBoostClassifier` (slow at 10M rows) are trained on a fixed-size
    time-stratified sample, and the report says so. This is stated, not hidden.
  - Everything else is trained on the full target set.
  - Data download and feature building are a one-time, cached step (Parquet). The order of work makes sure the
    required benchmark finishes before the extra analyses start, so a late analysis can't put the required marks at risk.

## 11. Left to the builder
- Report tooling (LaTeX/Overleaf vs Word), exact hyperparameter ranges, figure styling.
- Weather station mapping, G2 warm-up period at the start of 2023, seeds for deterministic models.

## Approaches considered
| Option | Trade-off | Decision |
|---|---|---|
| **BTS + NOAA weather** | Most features, so the best analysis story and resume value. More data engineering (timezones, weather join) | **Chosen by owner** |
| BTS only | Simpler, but loses the weather part of the information ladder | Rejected |
| Kaggle 2015 | Fastest start, but dated and very common on resumes | Rejected |

## Verification (end-to-end)
- `pytest` passes, including the leak tests and split-integrity tests.
- `python -m scripts.run_cv --checkpoint 6h|1h` writes fold × seed metrics for all models, and the majority baseline gives PR-AUC ≈ late rate.
- `python -m scripts.run_test` runs once and writes the final table with the test start date and flight count.
- The leakage canary shows a clearly inflated score, which confirms the checks catch leaks.
