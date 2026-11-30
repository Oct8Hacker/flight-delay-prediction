# Condensed report text

The submitted report (under 10 pages) is built from this file by `report/outline.yaml`. The full-length
sections, with every implementation link, stay in `docs/report/*.md`.

# Introduction

About one in five US departures leaves the gate at least 15 minutes late. We predict, at a checkpoint T before a flight's scheduled departure, whether it will (**LATE = 1** if actual minus scheduled gate departure ≥ 15 min, the US DOT on-time threshold), using only information known at T, and measure which information carries the signal. Cancelled flights are excluded; diverted flights left the gate and are kept.

We use two checkpoints with one pipeline and protocol. **T − 6 h** is the planning view, when most of the aircraft's day has not happened yet. **T − 1 h** is the gate view, when the inbound aircraft's status is usually known. Eleven models (two baselines, Decision Tree, Random Forest, logistic regression with and without PCA, and five boosting libraries) are compared on 6.6 million departures from the 30 busiest US airports, with 44 features in five groups.

**Main findings.** CatBoost is best, with test ROC-AUC 0.761 / PR-AUC 0.602 at T − 6 h and 0.858 / 0.788 at T − 1 h (test late rate 27.7%). Moving the checkpoint from 6 h to 1 h helps every model far more than switching models does, and the gain comes from the status of the aircraft's previous flight. The five tree ensembles are statistically tied; PCA does not help.

# Data

- **Flights:** US Bureau of Transportation Statistics (BTS) *Reporting Carrier On-Time Performance*, 18 monthly archives, January 2023 – June 2024, downloaded 27 November 2026 (SHA-256 of every archive in `data/MANIFEST.md`). Public US government data; BTS states no dataset-specific licence. It has scheduled and actual times, tail numbers and delays for all US carriers, but no air-traffic-control programmes, crew or maintenance data.
- **Weather:** Iowa Environmental Mesonet ASOS/METAR archive (public domain, attribution requested), 462,183 observations at the 30 target airports.
- **Airports:** OurAirports `airports.csv` (public domain), pinned to a commit, used for coordinates and IANA time zones.

We chose BTS because it is the only free source with the full US schedule, actual times and aircraft tail numbers, which the aircraft-rotation features need.

# Cleaning and preprocessing

- 10,309,218 scheduled flights; **136,609 cancellations removed**, leaving 10,172,609. Diverted flights are kept, with their arrival time missing unless they reached the scheduled destination.
- Scheduled local times are converted to UTC with each airport's time zone (`2400` = midnight of the next day); actual times are scheduled time plus the signed BTS delay, which avoids midnight-rollover errors in the raw clock times.
- Tail numbers are normalised (missing `N` prefix restored for numeric Allegiant registrations).
- A separate **raw schedule table** keeps every flight, including cancelled ones. Features that reconstruct "what was known at T" read it, because whether a flight will be cancelled is not known at T.
- Missing feature values are imputed inside each model pipeline (median plus missing-indicator for linear and sklearn models; native handling for XGBoost, LightGBM and CatBoost), fitted on each fold's training rows only.

# Exploratory analysis

On the 8.96 million development flights (to 30 April 2024), 20.3% are late. The late rate rises through the day as delays build up and varies by carrier and airport. The strongest pattern is the aircraft's previous flight: when the previous departure was early, 10.8% of flights left late; when it was 60–119 minutes late, 61.2% did. This motivated the rotation features (G5) and the strict "known by T" rule for them. Most flights leave on time or early, with a long tail of large delays.

# Split design and hold-out protocol

All splits are by time (UTC), never random: a random split would put flights from the same day, airport and aircraft rotation on both sides.

| Period | Scheduled departures (UTC) | Target flights | Use |
|---|---|---:|---|
| Development | 1 Jan 2023 – 30 Apr 2024 | 5,849,747 | Training, tuning, model choice |
| Gap | 1 May 2024 | 12,419 | Never used |
| **Test** | **2 May 2024 – 30 Jun 2024** | **768,541** | Scored once |

**Validation** is rolling-origin: four folds validate on January, February, March and April 2024, each training on everything before that month minus one day. Each fold runs with seeds 0, 1 and 2, so every score is a mean ± std over 12 runs. Two months is long enough to cover several weeks of each weekday and the start of summer, while leaving 16 months for development.

**Training sample.** As agreed with the teaching assistant, every fit uses at most 200,000 training flights, sampled evenly across weeks. Validation and test always score every flight.

**One-time test.** All settings and the best-model choice (by mean validation PR-AUC) were fixed first. One command then refit all 11 models on development data and scored the test period. It writes a lock file and refuses to run twice, after checking every input so a broken input cannot use up the test.

# The checkpoint rule and leak checks

For each flight, **T = scheduled departure (UTC) − h**. A feature may use (1) the published schedule and calendar, (2) events that actually happened at or before T (another flight's delay counts only if its *actual* time ≤ T; a weather report only if issued ≤ T), and (3) statistics fitted on development data only and frozen for the test period. The boundary is inclusive and tested on both sides. Cancellation and diversion flags have no timestamp, so no feature may read them.

Two automated checks enforce this on every build:

- **As-of check.** Every feature has a companion `asof__` timestamp (the latest source event it used); the build fails if any stamp is after T or missing.
- **Corruption check.** For sampled flights, every outcome after T is scrambled (and future timestamps pushed later), the features are rebuilt, and they must be identical. This catches leaks even when a builder reports its timestamps wrongly. The sample always includes edge cases (missing tails, first leg of the day, 00:00–04:00 departures, daylight-saving days). Real-data runs at all five checkpoints passed (1,448 rebuilds).

Eleven deliberately leaky builders (e.g. reading the previous leg's delay without the ≤ T check, taking the next weather report instead of the last) are all caught by tests in CI. As a sanity check, adding one deliberately leaky feature (previous-arrival delay without the ≤ T check) to LightGBM raised validation PR-AUC from 0.535 to 0.765 at T − 6 h, which shows how large an undetected leak would look.

# Column audit

Every raw column and every feature is classified as **known-in-advance** (fixed by the schedule), **observed-by-T** (an event at or before T, with an as-of stamp), **static** (reference data, or statistics fitted on development data and frozen) or **outcome-like** (this flight's outcome; never a feature). The dataset build refuses any feature with no audit row or with type outcome-like. The table below groups the model's 44 inputs and the raw columns; the generated per-column table (132 rows) is `reports/tables/column_audit.md` in the repository.

| Columns | Type | Justification |
|---|---|---|
| G1: `hour_local`, `dow`, `month`, `days_to/since_holiday`, `distance`, `sched_block_min` | known-in-advance | From the published schedule and calendar |
| G1: `carrier`, `origin`, `dest` | static | Identities fixed in the schedule |
| G2: late rates by carrier, origin, route, carrier×origin×hour | observed-by-T | Actual departures in the 90 completed days before T; frozen at 30 Apr 2024 for test |
| G3: departures, mean delay, late share in last 3 h; late inbound arrival share; overdue departures | observed-by-T | Only other flights whose actual event time is in (T − 3 h, T] |
| G4: temperature, wind, gust, visibility, ceiling, precipitation, thunderstorm, snow, fog, rain, report age, missing flag | observed-by-T | Latest METAR issued ≤ T, at most 3 h old |
| G5: `has_prev_leg`, `sched_turn_min`, `prev_same_station`, `legs_sched_before` | known-in-advance | From the schedule of the same tail number |
| G5: previous leg departed/arrived by T, its delays, inbound slack, known-late inbound, leg before that, legs flown by T | observed-by-T | Previous leg's actual times used only if ≤ T |
| BTS `DepDelay`, `ArrDelay` | outcome-like | Build the label; for *other* flights give event times, only when ≤ T |
| BTS `Cancelled`, `Diverted` | outcome-like | No timestamp, so never read by any feature |
| BTS `Tail_Number` | known-in-advance | Planned aircraft assignment (see Limitations) |
| BTS taxi, wheels, air time, arrival outcomes, delay causes, gate returns (25 columns) | outcome-like | Recorded after the flight; never read |

# Feature engineering

| Group | Describes | Changes with T? |
|---|---|---|
| **G1 Schedule** | Local hour, day, month, holiday distance (capped at 8 days), carrier, route, distance, block time | No |
| **G2 History** | Late rates over the previous 90 completed days, smoothed towards the network rate: (late + 50·p) / (n + 50) | At day boundaries |
| **G3 Congestion** | Origin airport activity in the last 3 h: departures, their mean delay and late share, late inbound arrivals, departures that are overdue | Yes |
| **G4 Weather** | Latest origin METAR within 3 h: wind, gusts, visibility, ceiling, precipitation, storms, report age | Yes |
| **G5 Rotation** | Same aircraft's previous legs: has it departed or arrived by T, its delays, and the **inbound slack** (scheduled departure minus the earliest arrival consistent with what is known at T) | Yes, strongly |

Calendar features use local time, because delays follow the local day and local time handles daylight saving. G2 uses only completed UTC days before T, so all flights predicted on the same day share one cutoff. G3's overdue count uses the raw schedule (including flights later cancelled) because a cancellation may not be known at T. G5 links legs of the same tail within 18 hours; when the previous leg has not departed, it uses the lower bound "already at least *x* minutes late".

# Model setup and tuning

| Model | Inputs and what is tuned |
|---|---|
| Majority / historical rate | Training late rate / G2 carrier×origin×hour rate (not tuned) |
| Decision Tree | Ordinal codes; depth, minimum leaf size, cost-complexity pruning α |
| Random Forest | Ordinal codes; trees, depth, minimum leaf size (√features per split) |
| Logistic Regression (± PCA) | Scaled numerics, one-hot categoricals; regularisation strength, PCA variance kept |
| AdaBoost, Gradient Boosting (sklearn) | Ordinal codes; number of learners, learning rate (and depth for GB) |
| XGBoost, LightGBM, CatBoost | Native categorical handling; trees, learning rate, depth or leaves |

No class reweighting is used, so probabilities stay comparable for Brier score and calibration. Hyperparameters are tuned separately at each checkpoint with Optuna: 10 trials per model (5 random, 5 TPE) on a 5% week-stratified development sample, choosing the best **mean validation PR-AUC over the four folds**. PR-AUC is the selection metric because the positive class is the minority and it measures how well late flights are ranked.

**Decision tree.** The tuned tree has depth 9, at least 25 flights per leaf and pruning α = 3.57 × 10⁻⁵ at both checkpoints. On the April fold, depth 3 → 9 raised PR-AUC from 0.406 to 0.481 (T − 6 h), while depth 12 added only 0.006, so deeper trees overfit for little gain. Pruning halved the number of leaves (280 → 138) with no loss in PR-AUC, giving a smaller, more stable tree.

**PCA.** PCA is applied after scaling and encoding, with logistic regression as the classifier.

| Variance kept | Components | April PR-AUC, T − 6 h | April PR-AUC, T − 1 h |
|---|---:|---:|---:|
| 80% | 24 | 0.434 | 0.609 |
| 90% | 34 | 0.449 | 0.626 |
| 95% (selected by tuning) | 43 | 0.462 | 0.663 |
| No PCA | — | 0.469 | 0.675 |

PCA always loses a little: the features are not redundant enough for compression to remove noise rather than signal, so plain logistic regression is preferred.


# Results

**Development cross-validation** (mean ± std over 4 folds × 3 seeds). The validation late rate is 20.9%, which is the PR-AUC of random ranking.

| Model | T−6h ROC-AUC | T−6h PR-AUC | T−1h ROC-AUC | T−1h PR-AUC |
|---|---:|---:|---:|---:|
| **CatBoost** | **0.758 ± 0.009** | **0.527 ± 0.044** | **0.849 ± 0.007** | **0.723 ± 0.037** |
| LightGBM | 0.755 ± 0.009 | 0.523 ± 0.043 | 0.847 ± 0.007 | 0.720 ± 0.037 |
| XGBoost | 0.754 ± 0.009 | 0.519 ± 0.044 | 0.846 ± 0.007 | 0.718 ± 0.037 |
| Gradient Boosting (sklearn) | 0.754 ± 0.007 | 0.518 ± 0.045 | 0.843 ± 0.007 | 0.712 ± 0.035 |
| Random Forest | 0.753 ± 0.007 | 0.515 ± 0.042 | 0.844 ± 0.007 | 0.713 ± 0.037 |
| AdaBoost | 0.729 ± 0.008 | 0.477 ± 0.041 | 0.826 ± 0.006 | 0.677 ± 0.038 |
| Decision Tree | 0.719 ± 0.009 | 0.471 ± 0.041 | 0.827 ± 0.007 | 0.686 ± 0.038 |
| Logistic Regression | 0.726 ± 0.009 | 0.455 ± 0.045 | 0.830 ± 0.006 | 0.671 ± 0.037 |
| PCA + Logistic Regression | 0.724 ± 0.007 | 0.452 ± 0.045 | 0.823 ± 0.006 | 0.661 ± 0.038 |
| Historical late rate (baseline) | 0.664 ± 0.015 | 0.330 ± 0.040 | 0.664 ± 0.015 | 0.331 ± 0.040 |
| Majority (baseline) | 0.500 ± 0.000 | 0.209 ± 0.032 | 0.500 ± 0.000 | 0.209 ± 0.032 |

**Test period**, scored once: 2 May – 30 June 2024, **768,541 flights**, 27.7% late (mean ± std over 3 seeds).

| Model | T−6h ROC-AUC | T−6h PR-AUC | T−6h Brier | T−1h ROC-AUC | T−1h PR-AUC | T−1h Brier |
|---|---:|---:|---:|---:|---:|---:|
| **CatBoost** | **0.761 ± 0.0004** | **0.602 ± 0.0009** | **0.161** | **0.858 ± 0.0002** | **0.788 ± 0.0001** | **0.115** |
| LightGBM | 0.758 ± 0.0003 | 0.599 ± 0.0013 | 0.162 | 0.857 ± 0.0002 | 0.787 ± 0.0002 | 0.116 |
| XGBoost | 0.755 ± 0.0007 | 0.595 ± 0.0010 | 0.163 | 0.855 ± 0.0002 | 0.784 ± 0.0003 | 0.117 |
| Gradient Boosting (sklearn) | 0.756 ± 0.0007 | 0.594 ± 0.0007 | 0.163 | 0.854 ± 0.0001 | 0.782 ± 0.0002 | 0.118 |
| Random Forest | 0.756 ± 0.0003 | 0.591 ± 0.0005 | 0.166 | 0.853 ± 0.0003 | 0.780 ± 0.0003 | 0.119 |
| AdaBoost | 0.734 ± 0.0013 | 0.557 ± 0.0013 | 0.182 | 0.835 ± 0.0007 | 0.748 ± 0.0008 | 0.150 |
| Decision Tree | 0.731 ± 0.0012 | 0.556 ± 0.0010 | 0.172 | 0.838 ± 0.0004 | 0.758 ± 0.0012 | 0.123 |
| Logistic Regression | 0.730 ± 0.0004 | 0.537 ± 0.0004 | 0.174 | 0.837 ± 0.0004 | 0.740 ± 0.0003 | 0.128 |
| PCA + Logistic Regression | 0.728 ± 0.0004 | 0.534 ± 0.0007 | 0.176 | 0.830 ± 0.0002 | 0.730 ± 0.0003 | 0.133 |
| Historical late rate (baseline) | 0.686 ± 0.0000 | 0.436 ± 0.0000 | 0.192 | 0.686 ± 0.0000 | 0.436 ± 0.0000 | 0.192 |
| Majority (baseline) | 0.500 ± 0.0000 | 0.277 ± 0.0000 | 0.204 | 0.500 ± 0.0000 | 0.277 ± 0.0000 | 0.204 |

- **The checkpoint matters more than the model.** From T − 6 h to T − 1 h every feature-based model gains about 0.09 ROC-AUC and 0.2 PR-AUC; the best and worst of them differ by only about 0.04 ROC-AUC.
- **Tree ensembles are tied.** CatBoost, LightGBM, XGBoost, sklearn GB and Random Forest are within 0.005 ROC-AUC, inside their fold-and-seed spread. CatBoost, chosen on validation before the test, is best on every test metric at both checkpoints.
- **Test confirms validation.** Test ROC-AUC is 0.002–0.012 above cross-validation for every model, with no sign of overfitting to the validation months. Test PR-AUC is higher mainly because more flights were late (the majority baseline rises from 0.209 to 0.277); ROC-AUC, which does not depend on the late rate, is the fairer comparison.
- **Baselines.** The majority baseline's PR-AUC equals the late rate, as expected. The historical late rate alone already reaches 1.6× the random PR-AUC. AdaBoost ranks well but has poor Brier scores, so its probabilities need recalibration.

# Extra analysis

**Which information helps (feature ladder).** We refit CatBoost and logistic regression adding one group at a time (fixed settings, folds and seeds). CatBoost validation PR-AUC:

| Checkpoint | G1 | + G2 history | + G3 congestion | + G4 weather | + G5 rotation |
|---|---:|---:|---:|---:|---:|
| T − 6 h | 0.319 | 0.332 | 0.389 | 0.396 | **0.526** |
| T − 1 h | 0.320 | 0.332 | 0.448 | 0.451 | **0.723** |

Rotation (G5) gives by far the largest gain, then congestion (G3); both matter twice as much at T − 1 h. Weather adds under 0.01 once congestion is known, probably because congestion already reflects its effect on the airport. Logistic regression shows the same order.

**How the signal grows towards departure.** With CatBoost's T − 6 h settings fixed and the same flights and folds, we rebuilt the features at five checkpoints:

| Lead time | 12 h | 6 h | 3 h | 1 h | 30 min |
|---|---:|---:|---:|---:|---:|
| ROC-AUC | 0.735 | 0.758 | 0.810 | 0.848 | 0.864 |
| PR-AUC | 0.481 | 0.527 | 0.643 | 0.722 | 0.765 |

The largest jump is between 6 h and 3 h (+0.116 PR-AUC). This is when the aircraft's previous leg usually departs: it has departed by T for 24% of flights at 6 h, 64% at 3 h and 94% at 1 h. This is the trade-off between warning time and accuracy that an airline would face.

**Novel metric: delay minutes captured at 10% (DMC@10).** The share of all delay minutes that falls in the 10% of flights the model ranks as riskiest. A random ranking captures 10%. On the test period CatBoost captures 33% at T − 6 h and 45% at T − 1 h, so flagging one flight in ten would cover a third to almost half of all delay minutes. Rankings differ slightly by metric (LightGBM leads DMC@10 at T − 6 h).

**What drives CatBoost (SHAP, 20,000 test flights).** At T − 6 h the top inputs are the carrier×origin×hour historical late rate (G2), inbound slack (G5) and overdue departures at the origin (G3). At T − 1 h inbound slack is by far the most important input, followed by whether the previous leg has arrived and its arrival delay; four of the top six inputs describe the previous flight. This explains the checkpoint effect.

**Calibration and weak spots.** At T − 6 h CatBoost's probabilities are slightly low (e.g. predicted 25%, observed 29%): it learned a late rate of about 21% and was tested on summer months with 28%, a seasonal shift that recalibrating on recent data would fix. At T − 1 h calibration is close to the diagonal. Performance is stable across the nine test weeks (ROC-AUC 0.852–0.866 at T − 1 h) but weakest for 6 am departures (ROC-AUC 0.66), which are rarely late and have no earlier leg that day to learn from.

# Limitations

- **Training sample:** each fit uses at most 200,000 of about 5 million available flights, so absolute scores are a lower bound (the comparison stays fair because every model shares the cap).
- **Small tuning budget:** 10 trials per model and checkpoint on a 5% sample may miss better settings.
- **One test window:** May–June 2024 covers the start of summer but no winter weather.
- **Tail swaps:** BTS records the aircraft that actually flew, not the planned one. A same-day swap made after T could leak into G5, and its size cannot be measured from these data.
- **Missing causes:** no air-traffic-control programmes, crew or maintenance data, which cause many delays.
- **Scope:** departures from the 30 busiest airports only, and departure delay only (not arrival delay or delay length). Cancelled flights are excluded, but a deployed model would also meet flights that are later cancelled.
