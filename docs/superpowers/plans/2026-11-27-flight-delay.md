# Flight Delay Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reproducible, leak-safe pipeline that predicts LATE (departure delay ≥ 15 min) at T−6h and T−1h for flights from the top 30 US airports. It covers BTS + IEM weather data, the full required benchmark, 6 extra analyses, and the results table and figures for the report.

**Architecture:** A Python package `flightdelay`. The steps run in a fixed order, each a CLI script that caches its output as Parquet: download → clean → features (5 groups, each masked by T) → time splits → tuning → CV → one-time test → analyses. Leak safety lives in two places: every feature builder takes an explicit `T` series, and `pytest` checks each builder against a naive "filter raw rows to ≤ T" recomputation.

**Tech Stack:** Python 3.11, pandas 2 + pyarrow, numpy, scikit-learn ≥1.4, xgboost, lightgbm, catboost, optuna, shap, matplotlib, timezonefinder, requests, pyyaml, pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-flight-delay-design.md`

## Global Constraints
- LATE = 1 iff `dep_delay_min >= 15` (config `late_threshold_min: 15`). Cancelled flights are excluded. Diverted flights are kept.
- Window 2023-01-01 → 2024-06-30. Dev ends 2024-04-30. Gap day 2024-05-01. **Test 2024-05-02 → 2024-06-30.**
- Folds (validation month, trained on everything before it minus a 1-day gap): 2024-01, 2024-02, 2024-03, 2024-04. Seeds `[0, 1, 2]`.
- Checkpoints `checkpoint_hours: [6, 1]`. T = `sched_dep_utc − h hours`. Time-curve analysis: `[12, 6, 3, 1, 0.5]`.
- Targets: flights whose origin is in the top 30 airports by departures in **dev data** (not test). Features use the full network.
- All timestamps are tz-aware UTC. A feature may only read an event whose event time is ≤ T. Fitted transforms are fitted on training rows only.
- Test is run once: `scripts/run_test.py` writes `reports/test/LOCK` and refuses to run again without `--force`.
- Tuning: Optuna TPE (seeded; the first 5 trials are random, the rest guided), objective = mean validation PR-AUC over the 4 folds (seed 0), `n_trials: 10` per model per checkpoint, on a time-stratified sample of `tune_sample_frac: 0.05`.
  Every model (`sample_only_models`) trains on at most `sample_only_rows: 200_000` time-stratified training rows per fit (agreed with the TA). Tuning trials score the 5% sample's validation flights; the benchmark CV scores every validation flight and the test run every test flight.
- Code is written by AI agents, but every module has a docstring explaining *why* its leak-safety rule exists (for the viva).

## Review Focus
1. **DST transitions** (2023-03-12, 2023-11-05, 2024-03-10): local→UTC conversion must not drop, duplicate or shift flights scheduled at nonexistent or ambiguous local times. Test in Task 3.
2. **G2 cutoff around midnight:** for a 03:00 flight at T−6h, T falls on the previous day. History must use only flights departed before `floor_day_utc(T)`, not before the flight's own date. Test in Task 6.
3. **Missing or placeholder tail numbers and first leg of the day:** rotation features are NaN with `g5_has_prev_leg = 0`, never a wrong aircraft's leg. Test in Task 9.
4. **Weather gaps:** an observation older than 3h → NaN and `g4_wx_missing = 1`, never a stale or future observation. Test in Task 8.
5. **Previous leg that hasn't departed by T:** its delay must not appear, only `g5_prev_departed_by_T = 0` and the lower bound `g5_prev_min_delay_by_T = max(0, T − prev_sched_dep)`. Test in Task 9.

## File Structure
```
configs/default.yaml                 all constants above
src/flightdelay/config.py            Config dataclass + load_config
src/flightdelay/data/bts.py          BTS download + raw read
src/flightdelay/data/airports.py     airport → tz, station
src/flightdelay/data/weather.py      IEM ASOS download + clean
src/flightdelay/clean.py             BTS cleaning → flights table (UTC)
src/flightdelay/features/{schedule,history,congestion,weather,rotation,build}.py
src/flightdelay/features/leak.py     as-of check + corruption check, reused by every group
src/flightdelay/audit.py             column audit table
src/flightdelay/split.py             dev/test masks + rolling folds
src/flightdelay/models/registry.py   build_model, MODEL_NAMES, CAT handling
src/flightdelay/models/spaces.py     Optuna search spaces
src/flightdelay/evaluate.py          metrics + run_cv
src/flightdelay/analysis/{ladder,time_curve,canary,calibration,slices,explain}.py
scripts/{download_data,build_dataset,tune,run_cv,run_test,run_analysis,make_tables}.py
notebooks/01_eda.ipynb               EDA figures for report
tests/                               mirrors src
reports/{figures,tables,test}/
docs/brief/  docs/superpowers/{specs,plans}/  data/ (git-ignored) data/MANIFEST.md (tracked)
```

---

### Task 0: Repo, environment, docs
**Files:** Create `pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md`, `configs/default.yaml`, `src/flightdelay/__init__.py`, `src/flightdelay/config.py`, `tests/test_config.py`, `docs/superpowers/specs/2026-11-27-flight-delay-design.md`, `docs/superpowers/plans/2026-11-27-flight-delay.md`. Move the PDF to `docs/brief/`.
**Interfaces — Produces:** `load_config(path: str | Path = "configs/default.yaml") -> Config` (frozen dataclass with every Global Constraints value; dates as `pd.Timestamp`, UTC).
- [ ] Split this plan file into the spec and plan docs above. `git init -b main`. Create the venv: `python -m venv .venv` and `pip install -e .[dev]`.
- [ ] Test `test_config_values`: `cfg.test_start == Timestamp("2024-05-02", tz="UTC")`, `cfg.dev_end == Timestamp("2024-04-30 23:59:59", tz="UTC")`, `cfg.checkpoint_hours == (6, 1)`, `cfg.seeds == (0, 1, 2)`, `cfg.late_threshold_min == 15`, `len(cfg.val_months) == 4`. Run it, see it FAIL, implement, see it PASS.
- [ ] `.gitignore`: `data/raw`, `data/interim`, `data/processed`, `.venv`, `*.parquet`, `catboost_info/`.
- [ ] Add `tests/fixtures/synthetic.py` (see Team workflow) with `test_synthetic_matches_schema` (columns and dtypes equal Task 3's list), and `.github/workflows/tests.yml` (Python 3.11, `pip install -e .[dev]`, `pytest -q`).
- [ ] Commit. `gh repo create flight-delay-prediction --private --source . --push`. Enable branch protection on `main` (1 review + passing checks). The owner adds Tanuj, Hrishabh, Om and Taneesh as collaborators.

### Task 1: BTS download + manifest
**Files:** `src/flightdelay/data/bts.py`, `scripts/download_data.py`, `tests/data/test_bts.py`
**Interfaces — Produces:** `bts_url(year:int, month:int) -> str` = `https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip`. `download_bts(cfg) -> list[Path]` (skips existing files, appends `file, url, sha256, downloaded_at_utc` rows to `data/MANIFEST.md`). `read_bts_month(zip_path) -> pd.DataFrame` reads only `BTS_COLUMNS` (FlightDate, Reporting_Airline, Tail_Number, Flight_Number_Reporting_Airline, Origin, Dest, CRSDepTime, DepTime, DepDelay, CRSArrTime, ArrDelay, CRSElapsedTime, Cancelled, Diverted, Distance) with compact dtypes.
- [ ] Tests: `test_bts_url_format` (2024, 1 → `..._2024_1.zip`). `test_read_bts_month` on a tiny fixture zip in `tests/fixtures/` → the columns equal `BTS_COLUMNS`.
- [ ] Implement, pass, commit. Then **start the real download in the background** (18 files, ~1.5 GB). Later tasks use fixtures while it runs.

### Task 2: Airports + IEM weather download/clean
**Files:** `src/flightdelay/data/airports.py`, `src/flightdelay/data/weather.py`, tests.
**Interfaces — Produces:** `load_airports(cfg) -> DataFrame[iata, lat, lon, tz]` (OurAirports CSV + `timezonefinder`, US airports with an IATA code). `download_asos(station_iata: str, start, end, out_dir) -> Path` (IEM `asos.py`, `tz=Etc/UTC`, `format=onlycomma`, `data=tmpf,sknt,gust,vsby,skyc1..4,skyl1..4,p01i,wxcodes`). `clean_asos(raw) -> DataFrame[iata, obs_utc, temp_f, wind_kt, gust_kt, vis_mi, ceiling_ft, precip_in, wx_ts, wx_snow, wx_fog, wx_rain]`, where `ceiling_ft` is the lowest BKN/OVC/VV layer, else 99999.
- [ ] Tests: `test_tz_lookup` (ATL → America/New_York, PHX → America/Phoenix, HNL → Pacific/Honolulu). `test_ceiling_parsing` (`skyc=[FEW,BKN,OVC], skyl=[2000,5000,9000]` → 5000; all CLR → 99999). `test_wx_flags` (`"-TSRA BR"` → ts=1, rain=1, fog=1).
- [ ] Implement, pass, commit. Weather is downloaded for the 30 target airports once Task 3 fixes the list.

### Task 3: Clean BTS → flights table
**Files:** `src/flightdelay/clean.py`, `scripts/build_dataset.py` (stage `clean`), `tests/test_clean.py`
**Interfaces — Produces:** `clean_bts(raw: DataFrame, airports: DataFrame, cfg) -> tuple[DataFrame, dict]` → `data/interim/flights.parquet` plus a cleaning-report dict (row counts per rule). Columns: `flight_id:int64, fl_date, carrier, tail, flight_num, origin, dest, distance, crs_elapsed_min, sched_dep_utc, sched_arr_utc, actual_dep_utc, actual_arr_utc, dep_delay_min, arr_delay_min, diverted:bool, late:int8`. `top_airports(flights, cfg) -> list[str]` (top 30 by dev-period departures).
- Rules: `sched_dep_utc` = local `FlightDate + CRSDepTime` (2400 → next day 00:00) localised with origin tz (`nonexistent="shift_forward"`, `ambiguous=True`). `sched_arr_utc = sched_dep_utc + CRSElapsedTime`. **`actual_dep_utc = sched_dep_utc + DepDelay`** (sidesteps the midnight rollover in `DepTime`). Same for arrival with ArrDelay (NaT if diverted). Drop: cancelled, missing DepDelay, origin with unknown tz. Trim tail numbers, treat blanks as missing, and restore the `N` prefix for values matching `^[0-9]{1,4}[A-Z]{0,2}$` (e.g. Allegiant `323NV` → `N323NV`). Keep other nonempty identifiers as reported. Assert that cleaned rows are unique on carrier, flight number, local flight date, and origin.
- [ ] Tests: `test_2400_rolls_to_next_day`. `test_actual_dep_uses_delay` (sched 23:50 local + 30 → next day 00:20). `test_dst_spring_forward` (2024-03-10 02:30 America/Chicago → 08:00Z). `test_cancelled_dropped_diverted_kept`. `test_late_label_boundary` (delay 14 → 0, 15 → 1). `test_allegiant_tail_is_normalized_and_only_empty_tails_are_missing`. `test_rejects_duplicate_flight_keys`.
- [ ] Implement, pass, commit. Run on the real data. Run `top_airports` and save `configs/airports_top{n_top_airports}.txt`. Kick off the weather download for those airports in the background.

### Task 4: EDA notebook
**Files:** `notebooks/01_eda.ipynb`, `reports/figures/eda_*.png`, `reports/tables/cleaning_report.csv`
- [ ] Figures: late rate by hour, day of week, month, carrier and airport. Delay distribution (log). Missingness per column. Late rate vs previous-leg delay. Monthly volume (shows the split boundaries). Only dev data, never test-period rows (filter `sched_dep_utc <= cfg.dev_end`). Assert that filter inside the notebook.
- [ ] Commit with outputs.

### Task 5: Split
**Files:** `src/flightdelay/split.py`, `tests/test_split.py`
**Interfaces — Produces:** `make_splits(df: DataFrame, cfg) -> Splits`, where `Splits(dev_idx: ndarray, test_idx: ndarray, folds: list[tuple[ndarray, ndarray]])` is keyed on `sched_dep_utc`. `time_stratified_sample(idx, df, frac|n, seed) -> ndarray` samples equally per calendar week.
- [ ] Tests: `test_no_overlap_and_gap` (max dev time < 2024-05-01 ≤ gap < min test time = 2024-05-02 00:00 UTC). `test_folds_forward_only` (for every fold, max train time < min val time − 1 day). `test_val_months` (fold k validates exactly month k). `test_sample_covers_all_weeks`.
- [ ] Implement, pass, commit.

### Task 6 (6a G1 — Aryan, 6b G2 — Om): Features G1 schedule + G2 history
**Files:** `src/flightdelay/features/schedule.py`, `history.py`, `tests/features/test_g1_g2.py`
**Interfaces — Consumes:** flights table. **Produces:** `build_g1_schedule(targets, *, tz: Mapping[str, str]) -> DataFrame` (`tz` = origin IATA → IANA zone, `FeatureInputs.tz`) with `g1_hour_local, g1_dow, g1_month` (origin local time), `g1_days_to_next_holiday, g1_days_since_holiday` (US federal holidays, each capped at 8), `g1_carrier, g1_origin, g1_dest` (category), `g1_distance, g1_sched_block_min`, plus `asof__g1_*` = 1970-01-01 UTC. *Revised (PR #14):* the scheduled-departures-per-hour count moved to G3 and must be counted from the raw schedule (cancellations included); counting cleaned rows leaks cancellations. `build_g2_history(targets, flights, T: Series) -> DataFrame` with `g2_rate_carrier, g2_rate_origin, g2_rate_route, g2_rate_carrier_origin_hour`. Each rate is a Bayesian-smoothed late rate (prior = global rate, m=50) over flights with `actual_dep_utc < floor_day_utc(T)`, using the last 90 days.
- Approach: daily aggregate counts per key, rolling 90-day sums, shifted by one day, then merge on `(key, floor_day_utc(T))`.
- [ ] Tests: `test_g2_uses_day_before_T_not_flight_date` (flight 2024-02-10 03:00Z with T=6h → cutoff 2024-02-09 00:00Z; a late flight at 2024-02-09 12:00Z must NOT count). `test_g2_matches_naive` (20 random targets on a synthetic table: compare with a brute-force filter-and-count). `test_g1_no_outcome_columns`.
- [ ] Implement, pass, commit.

### Task 7: Feature G3 congestion
**Files:** `features/congestion.py`, test.
**Interfaces — Produces:** `build_g3_congestion(targets, flights, T, window_h=3) -> DataFrame` with `g3_deps_last3h, g3_late_share_last3h, g3_mean_delay_last3h` (origin flights with `actual_dep_utc ∈ (T−3h, T]`), `g3_overdue_now` (origin flights scheduled before T and not departed by T), `g3_dest_arr_late_share_last3h` (arrivals at the target's origin with `actual_arr_utc ∈ (T−3h, T]`).
- Approach: per airport, sort events by time, `np.searchsorted` on cumulative sums.
- [ ] Tests: `test_g3_matches_naive` (random targets vs brute force). `test_g3_excludes_event_at_T_plus_1min`. `test_g3_includes_event_exactly_at_T`. `test_overdue_counts_undeparted`.
- [ ] Implement, pass, commit.

### Task 8: Feature G4 weather
**Files:** `features/weather.py`, test.
**Interfaces — Produces:** `build_g4_weather(targets, weather, T, max_age_h=3) -> DataFrame` with `g4_temp_f, g4_wind_kt, g4_gust_kt, g4_vis_mi, g4_ceiling_ft, g4_precip_in, g4_ts, g4_snow, g4_fog, g4_rain, g4_obs_age_min, g4_wx_missing`. Uses `pd.merge_asof(direction="backward")` on `obs_utc ≤ T`, by origin. The age tolerance is inclusive. For duplicate reports at a station and timestamp, select the report with the most nonmissing G4 measurements and use source order to break equal counts (last wins). A missing or stale match leaves all measurements and age missing and sets `g4_wx_missing=1`. Matched features carry the observation timestamp in `asof__`. When no eligible report exists, the missing flag is stamped at `T`. Expose `G4_FEATURES` and `G4_AUDIT_ROWS` for the dataset builder.
- [ ] Tests: `test_g4_never_uses_future_obs` (obs at T+1min ignored). `test_g4_stale_obs_is_missing` (obs at T−3h01m → NaN, missing=1). `test_g4_picks_latest_before_T`. Cover the duplicate-report rule and run both leak checks for each configured time-curve checkpoint, using 40 randomly selected targets for corruption.
- [ ] Implement, pass, commit.

### Task 9: Feature G5 rotation
**Files:** `features/rotation.py`, `tests/features/test_g5_rotation.py`.
**Interfaces — Produces:** `build_g5_rotation(targets, flights, T, *, tz, schedule=None, max_gap_h=None) -> DataFrame` aligned to `targets.index`, each column with its `asof__` stamp, plus `G5_FEATURES` and `G5_AUDIT_ROWS`. `tz` maps origin IATA → IANA zone (`dict(zip(airports.iata, airports.tz))`). `schedule` = the raw schedule including cancelled flights (cleaned columns; cancelled rows have NaT actual times). When given, it replaces `flights` as the chain. Columns:
  - schedule (known in advance): `g5_has_prev_leg`, `g5_sched_turn_min` (target sched dep − prev sched arr), `g5_prev_same_station` (prev lands at the target's origin), `g5_legs_sched_before` (tail's legs scheduled earlier on the target's **origin-local** day: not `fl_date`, because of BTS "2400").
  - observed by T (actual time ≤ T): `g5_prev_departed_by_T`, `g5_prev_dep_delay` (NaN unless departed by T), `g5_prev_min_delay_by_T` (if not departed: `max(0, T − prev_sched_dep)` minutes, else prev_dep_delay), `g5_prev_arrived_by_T`, `g5_prev_arr_delay` (NaN unless arrived by T), `g5_inbound_slack_min` (target sched dep − earliest inbound arrival consistent with T: actual arrival, else actual dep + block, else max(prev sched dep, T) + block), `g5_known_late_inbound` (slack < 0), `g5_prev2_dep_delay` (leg before previous, if departed by T), `g5_legs_flown_by_T`.
- Prev leg = the same tail's leg with the latest `sched_dep_utc` strictly before the target's (ties → later `sched_arr_utc`, then `flight_num`; a tied leg is never the previous one), with target sched dep − prev sched arr ≤ `rotation_max_gap_h` (18 h). Found with `merge_asof` by tail on the schedule.
- Diverted previous leg = departed, not arrived. Cancelled previous leg (raw schedule) = not departed by T. The `diverted`/`cancelled` flags are never read. NaN or invalid tails (not "N" + digit) → all NaN and `g5_has_prev_leg = 0`. **Known gap until the raw schedule exists:** the cleaned-table fallback skips a cancelled previous leg (documented by a test).
- [ ] Tests: hidden-until-departed, overdue lower bound, arrival at T vs T+1 min, known late inbound, diverted prev, cancelled prev (schedule) vs fallback gap, NaN/invalid tail, 18 h gap boundary, prev from another station overnight, tied sched_dep, prev2 never from another tail, 2400 leg counted on its local day, Allegiant tails, `test_g5_matches_naive` at 6 h/1 h/0.5 h, plus the as-of and corruption leak checks (including with a schedule that has cancelled legs).
- [ ] Implement, pass, commit.
- [ ] TODO: G5 checkpoint ablation: how much rotation information adds vs lead time (`scripts/analysis/g5_checkpoint_ablation.py`). Not a measure of the tail-swap effect.

### Task 10: Build dataset + column audit
**Files:** `features/build.py`, `src/flightdelay/audit.py`, `scripts/build_dataset.py` (stage `features`), `tests/test_build_and_audit.py`
**Interfaces — Produces:** `build_features(flights, weather, cfg, checkpoint_h: float, *, tz, schedule=None, target_airports=None) -> DataFrame` = meta columns `META_COLS = [flight_id, sched_dep_utc, origin, late, dep_delay_min]` + all `g1_…g5_` columns, for flights whose origin is in `target_airports` (default `configs/airports_top{n_top_airports}.txt`). `tz` = origin → IANA zone. `schedule` = the raw schedule from the clean stage (cancelled and diverted legs included), passed to G3 and G5. `--stage features` fails if `data/interim/schedule.parquet` is missing. Saved by `write_features` as `data/processed/features_T{h:g}h.parquet` (`features_T6h`, `features_T0.5h`). `build_group_table(targets, T, FeatureInputs, cfg)` returns all groups *with* `asof__` stamps (used by the end-to-end leak test). `GROUPS` is the registry of builders and their call adapters (plan signatures). A missing builder raises `MissingBuilderError` naming the group, module and owner; there is never a placeholder. Each group's output is checked: aligned to `targets.index`, own `gX_` prefix, `assert_asof_before_T`. Then the audit checks run (`unaudited`, `outcome_like`) and the stamps are dropped. `feature_groups(df) -> dict[str, list[str]]` by prefix. `CAT_COLS = [g1_carrier, g1_origin, g1_dest]` (category with `str` categories, so they round-trip through Parquet). `scripts/build_dataset.py --stage features [--checkpoint H ...]` writes every checkpoint plus `reports/tables/column_audit.{csv,md}`. The tests run the real G1, G2 and G5. Until G3 (PR #19) and G4 (PR #18) merge, they use the stand-ins in `tests/fixtures/stub_builders.py` (registered under the real module names, tests only).
- [ ] Tests: `test_every_feature_is_audited`. `test_no_outcome_like_in_features` (audit_type `outcome-like` ∩ feature cols = ∅). `test_meta_not_in_features`. `test_end_to_end_leak` (synthetic flights; corrupt every event after T for each target, rebuild, and assert features are unchanged). **This is the key leak test.** Built on `leak.assert_no_future_dependence` (corruption) plus `leak.assert_asof_before_T` (as-of stamps) on the combined table.
- [ ] Implement, pass, commit. Run both checkpoints on the real data. Record the row counts.
- **Column audit (as built):** `src/flightdelay/audit.py`, with four types: `known-in-advance / observed-by-T / static / outcome-like` (`static` = reference data, or statistics fitted on dev data only and frozen for test). `column_audit() -> list[AuditRow]` replaces the `COLUMN_AUDIT` constant, because group rows are read fresh from each builder module: every group defines `GX_AUDIT_ROWS` (AuditRow or `(column, source, audit_type, justification)` tuples, columns prefixed `gX_`) in its builder module, and `audit.py` collects them. `unaudited(cols)` and `outcome_like(cols)` back `test_every_feature_is_audited` and `test_no_outcome_like_in_features`. `python -m flightdelay.audit` regenerates `reports/tables/column_audit.{csv,md}`.

### Task 11: Models, search spaces, metrics, CV runner
**Files:** `models/registry.py`, `models/spaces.py`, `evaluate.py`, tests.
**Interfaces — Produces:** `MODEL_NAMES = ["majority","hist_rate","decision_tree","random_forest","logreg","pca_logreg","adaboost","sklearn_gb","xgboost","lightgbm","catboost"]`. `build_model(name, params: dict, seed: int) -> sklearn estimator`.
- Each is a Pipeline. Linear/PCA models use median-impute + missing-indicator + StandardScaler + OneHot(min_frequency=100) for `CAT_COLS`. Trees use ordinal encoding. CatBoost uses native cat features. LightGBM/XGB use native categorical.
- `hist_rate` = a `predict_proba` that returns `g2_rate_carrier_origin_hour`.
`SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict]]`, kept small for 10 trials on 200k rows: each model tunes its 2–3 most important settings and fixes the rest. DT: `max_depth 3–12, min_samples_leaf 20–1000 log, ccp_alpha 0–1e-3`. RF: `n_estimators 100–200, max_depth 6–16, min_samples_leaf 10–500 log` (`max_features=sqrt`). LR: `C 0.01–10 log`; `pca_logreg` adds `n_components ∈ {0.80, 0.90, 0.95}`. Boosters: tree count (≤300), learning rate (0.05–0.2) and depth/leaves. `class_weight` is not tuned (it would distort the probabilities Brier and calibration read).
`score(y, p, delay_min) -> dict` with keys `roc_auc, pr_auc, brier, dmc_at_10` (delay-minutes captured in the top 10% of p: Σ max(delay,0) over the top-10% flights / Σ max(delay,0) over all flights).
`run_cv(name, df, splits, params, seeds, feature_cols) -> DataFrame[model, checkpoint, fold, seed, roc_auc, pr_auc, brier, dmc_at_10, fit_seconds]`.
- [ ] Tests: `test_every_model_fits_tiny` (all 11 fit and predict probabilities in [0,1] on 2k synthetic rows). `test_majority_pr_auc_equals_prevalence`. `test_dmc_perfect_ranking_is_max` and `test_dmc_random_approx_k`. `test_pipeline_fits_scaler_on_train_only` (val-only extreme values don't change the scaler mean).
- [ ] Implement, pass, commit.

### Task 12: Tune + CV on both checkpoints
**Files:** `scripts/tune.py`, `scripts/run_cv.py`, outputs `configs/tuned/{model}_T{h}h.json`, `reports/tables/cv_raw.csv`, `reports/figures/dt_pruning_curve.png`, `reports/figures/pca_explained_variance.png`
- [ ] `python scripts/tune.py --checkpoint 6 --all` and `--checkpoint 1 --all` (runs in the background; logs Optuna studies to `reports/tuning/*.db`).
- [ ] DT justification figure: validation PR-AUC vs `max_depth` and vs `ccp_alpha` (from the cost-complexity pruning path). PCA figure: cumulative explained variance plus PR-AUC vs n_components, with the no-PCA LR as a horizontal line.
- [ ] `python scripts/run_cv.py --checkpoint 6` and `--checkpoint 1` → `cv_raw.csv`. Expected: 11 models × 4 folds × 3 seeds × 2 checkpoints rows. Majority PR-AUC ≈ late rate. Commit.

### Task 13: One-time test run
**Files:** `scripts/run_test.py`, `tests/test_run_test_lock.py`
**Interfaces — Produces:** refit each tuned model on all dev rows (3 seeds) → `reports/test/test_metrics.csv`, `test_predictions_T{h}h.parquet`, plus `reports/test/LOCK` containing the test start date and the flight count per checkpoint. In the same run it also produces the pre-declared test analyses (Task 15: calibration, weekly drift, slices, SHAP).
- [ ] Test `test_refuses_second_run_without_force`. Implement, pass, commit.
- [ ] Run once, **only after Tasks 12 and 15's code are merged**. Commit outputs.

### Task 14: Extra analyses on validation folds
**Files:** `analysis/ladder.py`, `analysis/time_curve.py`, `analysis/canary.py`, `scripts/run_analysis.py`, tests.
**Interfaces — Produces:** `information_ladder(df, splits, model="lightgbm") -> DataFrame[checkpoint, groups, roc_auc_mean/std, pr_auc_mean/std]` (cumulative G1, +G2, +G3, +G4, +G5) plus a G2-frozen-at-dev-end sensitivity row. `time_curve(flights, weather, cfg, hours=[12,6,3,1,0.5])`. `leak_canary(df_with_leak, splits)` (adds `canary_prev_arr_delay_unmasked`) → leaky vs clean scores.
- Figures: `ladder.png` (grouped bars, both checkpoints), `time_curve.png`, `canary.png`.
- [ ] Tests: `test_ladder_groups_are_cumulative`. `test_canary_feature_actually_leaks` (on synthetic data, the canary column differs from `g5_prev_arr_delay` for some row where arrival > T).
- [ ] Implement, run, commit.

### Task 15: Test-set analyses (code only; executed by Task 13)
**Files:** `analysis/calibration.py`, `analysis/slices.py`, `analysis/explain.py`
**Interfaces — Produces:** `calibration_report(y, p) -> (DataFrame bins, brier)` + reliability figure. `slice_metrics(pred_df, by=["week","origin","hour_local","g4_ts|g4_snow|g4_wx_missing"]) -> DataFrame`. `shap_summary(model, X_sample, out_png)` using TreeExplainer on 20k rows.
- [ ] Tests on synthetic predictions (perfect calibration → bins on the diagonal; slice counts sum to the total). Commit before Task 13 runs.

### Task 16: Results table + README
**Files:** `scripts/make_tables.py`, `reports/tables/results_{cv,test}.{csv,md,tex}`, `README.md`
- [ ] Results table: rows = models, columns = checkpoint × {ROC-AUC, PR-AUC, Brier, DMC@10} as `mean ± std` (CV) and test mean ± std over seeds. Bold the best value per column. The test-period header states the start date and flight count.
- [ ] README: project summary, data sources + licences + download dates (from MANIFEST), reproduce commands in order, headline figure, link to report. Commit and push.

---

## Team workflow (decided by owner): build-by-owner, review-by-peer
- Each member builds their own tasks with their own AI agent (e.g. Claude Code running `superpowers:executing-plans` on just their tasks). They work on a branch named after the feature it adds, `feature/<what-it-adds>` (e.g. `feature/time-split`, `feature/g1-schedule-features`, `feature/bts-download`, `feature/boosting-models`) — never `task-NN` and open a PR to `main`.
- **Another member reviews every PR** (pairs below). The reviewer checks the task's tests and Interfaces block against this plan. They must be able to explain the code, since that's viva prep. Merge only after approval plus green CI.
- Task 0 adds GitHub Actions running `pytest` on every PR, plus branch protection on `main` (1 approving review required).
- Interfaces blocks are the contract between people. Changing one means telling the consumers and updating this plan in the same PR.
- **Parallel start on Day 1:** Task 0 also ships `tests/fixtures/synthetic.py` with `make_synthetic_flights(n_days=10, n_airports=4, n_tails=30, seed=0) -> DataFrame` (exact Task 3 schema, including a DST day, a 2400 time, NaN tails and diverted rows) and `make_synthetic_weather(flights, seed=0) -> DataFrame` (Task 2 `clean_asos` schema). Everyone develops against these until the real data lands.

**Each feature group is built by one person** (decided by owner). Every person owns exactly one of G1–G5, plus a pipeline area.

| Builder | Feature group | Other tasks | Reviewer |
|---|---|---|---|
| Aryan | **G1 Schedule** (Task 6a) | 0 (first, today), 5 split, 13 test run, 16 results + integration | Tanuj |
| Tanuj | **G4 Weather** (Task 8) | 1 BTS download, 2 airports + weather data, 3 cleaning, 4 EDA | Hrishabh |
| Hrishabh | **G5 Rotation** (Task 9) | 10 build dataset + column audit + end-to-end leak test | Aryan |
| Om | **G2 History** (Task 6b) | 11a model framework + majority/hist_rate/DT/RF/LR/PCA + metrics + CV runner, 12 tuning + CV runs | Taneesh |
| Taneesh | **G3 Congestion** (Task 7) | 11b boosting models (AdaBoost, sklearn GB, XGBoost, LightGBM, CatBoost), 14 + 15 analyses | Om |

- Every feature builder follows the same contract: `build_gX(targets, flights_or_weather, T) -> DataFrame` aligned to `targets.index`, all columns prefixed `gX_`, a `test_gX_matches_naive` brute-force check, and that group's rows added to `COLUMN_AUDIT` (Hrishabh merges them in Task 10).
- **As-of stamps (leak contract):** next to every feature `gX_name` the builder returns `asof__gX_name` (tz-aware UTC): the latest source-event time the value depends on. Use `leak.known_in_advance(index)` for schedule/calendar-only features. NaT is allowed only where the value is NaN. The `asof__` prefix never matches `^g[1-5]_`, so it can't reach a model; `build_features` checks the stamps, then drops them.
- Each group's tests call both checks from `flightdelay.features.leak` on its builder: `assert_asof_before_T(build_gX(...), T)` and `assert_no_future_dependence(build_gX, targets, events, T, FLIGHT_OUTCOMES | WEATHER_OUTCOMES)`. The second check scrambles every outcome after T and asserts the features don't change.
- Task 6 is split into **6a G1** (`features/schedule.py`, tests `test_g1_*`) and **6b G2** (`features/history.py`, tests `test_g2_*`). Same specs as written in Task 6.
- Task 11 is split into **11a** (Om: `registry.py` framework, `spaces.py`, `evaluate.py`, and the non-boosting models) and **11b** (Taneesh: adds the 5 boosting entries to `registry.py`/`spaces.py` behind the same `build_model` interface). 11b's PR goes after 11a merges.

Dependency order: Task 0 → in parallel on synthetic data: 1, 2, 5, 6a, 6b, 7, 8, 9, 11a, 15 → 3 (real flights) → 11b → 10 → 12 → 14 → 13 → 16.

## Schedule (4 days) and report ownership
Each person also **owns the report section and viva depth** for their area. Everyone reads the whole report before the viva.

| Day | Tasks | Notes |
|---|---|---|
| Day 1 (Nov 27–28) | 0, 1, 2, 3, 4, 5 | Start the BTS download in the first hour. Weather download after Task 3 |
| Day 2 (Nov 28–29) | 6, 7, 8, 9, 10, 11 | Leak tests are the gate. Kick off tuning overnight |
| Day 3 (Nov 29–30) | 12, 15, 14, then 13 | Required benchmark done first, then test run once |
| Day 4 (Nov 30–Dec 1) | 16, report, viva prep | Report compiled from tables/figures |

| Member | Report sections (+ viva depth) |
|---|---|
| Aryan | Split design + hold-out protocol, G1 subsection, results, limitations, final report assembly |
| Tanuj | Dataset (source/licence/coverage), cleaning + preprocessing, EDA, G4 subsection |
| Hrishabh | Feature engineering overview, checkpoint rule, column audit, G5 subsection |
| Om | Model setup + tuning: DT (pruning), RF, PCA analysis; G2 subsection |
| Taneesh | Boosting models; extra analysis (ladder, time curve, novel metric, canary, calibration, drift/slices, SHAP); G3 subsection |

## Self-review notes
- Spec coverage: every design section maps to a task. §3 → 1–3, §4 → 3, §5 → 6–10, §6 → 5, 13, §7 → 11–12, §8 → 14–15, §9 → 0, 10, 16.
- The NOAA ISD source is replaced by the IEM ASOS archive (same observations). This is recorded in the design table.
