# Flight delay prediction — split design, schedule features, results and limitations

## Split design and hold-out protocol

The task is to predict, at a checkpoint T before a flight's scheduled departure, whether it will leave the gate at least 15 minutes late. Flights are ordered in time, and a deployed model only ever predicts the future, so every split in the project is by time and never by random sampling. A random split would put flights from the same day, airport and aircraft rotation on both sides of the split, and the model would be scored on conditions it had already seen.

All times are converted to UTC before splitting. The 18 months of data are divided into three consecutive periods:

| Period | Scheduled departures (UTC) | Target flights | Purpose |
|---|---|---|---|
| Development | 1 Jan 2023 – 30 Apr 2024 | 5,849,747 | Training, tuning and model selection |
| Gap day | 1 May 2024 | 12,419 | Never used |
| Test (holdout) | 2 May 2024 – 30 Jun 2024 | 768,541 | Scored once, after every decision was fixed |

The gap day decides which flights belong to which split: flights scheduled on 1 May are neither development nor test targets, so the last development flights and the first test flights are a full day apart. It does not by itself limit what the features may read. That is a separate rule: every feature may only use information available at its own checkpoint T, which the as-of stamps and the leak tests enforce. For example, test flights' recent congestion and previous-flight features may use earlier test-period events that had happened by T, while their historical late rates (G2) use a snapshot of outcomes up to the end of the development period.

**Validation.** Model choices are made with rolling-origin cross-validation inside the development period. Each of the four folds validates on one month (January, February, March and April 2024) and trains on everything before that month, minus one day. Each fold therefore only uses the past to predict the next month, the same way the final model is used on the test period. Every fold is run with three seeds (0, 1, 2), and results are reported as the mean and standard deviation over the 4 × 3 = 12 runs. The validation months hold between 335,739 and 381,570 flights, with late rates from 16.3% (February) to 24.4% (January). This difference between months is the main source of the spread in PR-AUC.

**Training sample.** As agreed with the teaching assistant, every fit trains on at most 200,000 flights, sampled evenly across calendar weeks from the training side of the split so that every season keeps its share. Tuning uses a 5% week-stratified sample of the development flights, taken before the folds are built, so each tuning trial is also scored on the validation flights inside that sample. The final cross-validation scores every flight in each validation month, and the test run scores every test flight, so for the reported results the cap limits how much each model learns from, not how reliably it is measured. All fitted steps (imputation, scaling, encoding, PCA) sit inside an sklearn pipeline and are fitted on the training rows of each fold only.

**The one-time test.** The settings of every model and the choice of the best model (by mean validation PR-AUC) were fixed before the test period was opened. A single command then refits all 11 models with their tuned settings on 200,000 development flights for each seed, scores all 768,541 test flights at both checkpoints, and writes the pre-declared test analyses: calibration, per-slice results and SHAP for the best model. The command writes a lock file when it starts and refuses to run again. It also checks every input before claiming the lock (feature file schema, complete CV results, settings for every model), so a missing or broken input cannot use up the test period. The test scores are therefore an unbiased estimate of how the chosen models would have performed if deployed on 2 May 2024.

## G1 schedule features

G1 contains what the timetable says about a flight. All of it is published before the flight, so it is known at any checkpoint and is identical at T − 6 h and T − 1 h.

| Feature | Meaning |
|---|---|
| `g1_hour_local` | Scheduled departure hour in the origin airport's local time |
| `g1_dow`, `g1_month` | Local day of week and month |
| `g1_days_to_next_holiday`, `g1_days_since_holiday` | Days to the next and since the last US federal holiday, capped at 8 |
| `g1_carrier`, `g1_origin`, `g1_dest` | Operating carrier and route endpoints (categorical) |
| `g1_distance` | Route distance |
| `g1_sched_block_min` | Scheduled gate-to-gate time |

Calendar features use local time, because delays follow the local day: morning banks, evening peaks and holiday travel are local events. Local times are computed per origin airport from its IANA time zone, so daylight-saving changes and airports without daylight saving (Phoenix, Honolulu) are handled correctly, and a 23:30 local departure stays on its local date rather than moving to the next UTC day. Holiday distances are capped so that ordinary weeks do not get distinct values. Every G1 column is listed in the column audit as known in advance or static, with its source BTS column.

## Results

### Development cross-validation

Mean over 4 folds × 3 seeds; standard deviations are about ±0.007–0.009 for ROC-AUC and ±0.04 for PR-AUC. The late rate in the validation months is 20.9%, which is the PR-AUC of a model that ranks at random.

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

**The checkpoint matters more than the model.** Moving the prediction from six hours to one hour before departure raises ROC-AUC by about 0.09 and PR-AUC by about 0.20 for every model that uses features. The best and worst feature-based models differ by only about 0.04 ROC-AUC at either checkpoint. At T − 1 h, the aircraft's previous flight has usually departed or landed, and its delay largely carries over to the next flight. At T − 6 h, that information mostly does not exist yet.

**Tree ensembles form one group.** CatBoost, LightGBM, XGBoost, Random Forest and sklearn Gradient Boosting are within about 0.005 ROC-AUC of each other, which is inside their seed and fold spread. CatBoost has the highest mean PR-AUC at both checkpoints and was selected, before the test period was opened, as the model explained with SHAP.

**PCA does not help.** PCA before logistic regression keeps 95% of the variance at both checkpoints and costs 0.002–0.007 ROC-AUC. The one-hot and scaled features are not redundant enough for the compression to remove noise rather than signal.

**Baselines behave as expected.** The majority baseline's PR-AUC equals each validation month's late rate exactly, and its ROC-AUC is 0.5. The historical late rate uses only flights up to the previous day, so it is the same at both checkpoints; its PR-AUC of 0.330 is already about 1.6 times the random level.

**Probabilities.** AdaBoost ranks flights well but has a much worse Brier score (0.164 at T − 6 h against about 0.135 for the other ensembles), so its probabilities should not be read as delay chances without recalibration.

### Test period

The test period was opened once, after every setting and the best-model choice had been fixed. It contains 768,541 flights from 2 May to 30 June 2024, of which 27.7% left at least 15 minutes late. Scores are the mean over three seeds; the seed standard deviation is at most 0.002 for every model.

| Model | T−6h ROC-AUC | T−6h PR-AUC | T−6h Brier | T−1h ROC-AUC | T−1h PR-AUC | T−1h Brier |
|---|---|---|---|---|---|---|
| **CatBoost** | **0.761** | **0.602** | **0.161** | **0.858** | **0.788** | **0.115** |
| LightGBM | 0.758 | 0.600 | 0.162 | 0.857 | 0.787 | 0.116 |
| XGBoost | 0.756 | 0.595 | 0.163 | 0.855 | 0.784 | 0.117 |
| sklearn Gradient Boosting | 0.757 | 0.594 | 0.163 | 0.854 | 0.782 | 0.118 |
| Random Forest | 0.756 | 0.591 | 0.166 | 0.853 | 0.780 | 0.119 |
| AdaBoost | 0.734 | 0.557 | 0.182 | 0.835 | 0.748 | 0.150 |
| Decision Tree | 0.731 | 0.556 | 0.172 | 0.838 | 0.758 | 0.123 |
| Logistic Regression | 0.730 | 0.537 | 0.174 | 0.837 | 0.740 | 0.129 |
| PCA + Logistic Regression | 0.729 | 0.534 | 0.176 | 0.830 | 0.730 | 0.133 |
| Historical late rate | 0.686 | 0.436 | 0.192 | 0.686 | 0.436 | 0.192 |
| Majority | 0.500 | 0.277 | 0.204 | 0.500 | 0.277 | 0.204 |

**The validation choice held on unseen data.** CatBoost, selected on mean validation PR-AUC before the test period was opened, has the best ROC-AUC, PR-AUC and Brier score at both checkpoints. The rest of the ranking is broadly similar to cross-validation, with small swaps between models whose scores are close; for example, at T − 1 h Logistic Regression is slightly ahead of the Decision Tree in cross-validation ROC-AUC (0.830 against 0.827) but slightly behind it on the test period (0.837 against 0.838).

**Test scores are close to cross-validation.** For every learned model, test ROC-AUC is between 0.002 and 0.012 above the cross-validation mean (CatBoost 0.761 against 0.758 at T − 6 h, 0.858 against 0.849 at T − 1 h); the historical-rate baseline rises by 0.022. There is no sign of a drop on unseen data, which a model overfitted to the validation months would show, although two months of test data cannot rule out every form of overfitting. PR-AUC is clearly higher on the test period. Part of that comes from the share of late flights: the majority baseline, whose PR-AUC equals that share, rises from 0.209 to 0.277. These scores do not separate that from other differences between the periods. Relative to that baseline, CatBoost's PR-AUC is 2.2 times the random level at T − 6 h and 2.8 times at T − 1 h, below the cross-validation ratios (2.5 and 3.5): when more flights are late, the random level is higher and the same ranking skill gives a smaller ratio. ROC-AUC, which does not depend on the late rate, is the cleaner comparison.

**The checkpoint effect is confirmed.** From T − 6 h to T − 1 h, CatBoost gains 0.097 ROC-AUC and 0.187 PR-AUC on the test period. The 10% of flights it flags as riskiest hold 33% of all delay minutes at T − 6 h and 45% at T − 1 h, against 10% for random flagging.

**What drives the predictions.** SHAP values for CatBoost on 20,000 test flights show that at T − 6 h the most important inputs are the historical late rate for the carrier, origin and hour (G2), the inbound slack, i.e. the time between the earliest arrival of the incoming aircraft that is known at T and this flight's departure (G5) and the number of overdue departures at the origin (G3). At T − 1 h the previous flight's status takes over: the inbound slack is by far the most important input, followed by whether the previous flight has already arrived (G5), the historical late rate (G2) and the previous flight's arrival delay (G5); four of the top six inputs describe the previous flight. This matches the reason for the checkpoint effect.

**Calibration.** At T − 6 h CatBoost's probabilities are slightly too low across the range (for example, flights given 25% left late 29% of the time), and the Brier score is worse than in cross-validation (0.161 against 0.134). The models learned a late rate of about 21% and were tested on months with about 28%, a seasonal shift that recalibration on recent data would correct. At T − 1 h calibration is close to the diagonal.

**Where the model is weaker.** Per-slice results for CatBoost are stable across the nine test weeks (ROC-AUC 0.852–0.866 at T − 1 h). They are weakest for early-morning departures (6 am local: ROC-AUC 0.66 at both checkpoints), which are rarely late (9%) and have no earlier flight of the day for the aircraft, and for small slices such as Hawaiian Airlines (1,222 flights). Airports range from 0.83 (Detroit) to 0.88 (LaGuardia) at T − 1 h.

## Limitations

- **Training sample.** Every model learns from at most 200,000 flights, while the folds have 4.4–5.5 million available (5.8 million for the final refit). The more flexible models would probably gain a little from more data, so the absolute scores are a lower bound. All models share the same cap, so the comparison between them stays fair.
- **Small tuning budget.** Ten trials per model and checkpoint on a 5% sample can miss better settings, and narrowing the search ranges to fit the time limit fixed some secondary settings at standard values.
- **Training split across machines.** Tuning and CV ran on five laptops. They used the same feature files (checked by SHA-256), the same training code and fixed seeds, but small numerical differences between machines cannot be ruled out entirely.
- **One test window.** The test period covers May and June 2024 only. It includes the start of summer but no winter weather, so test performance may not hold in other seasons.
- **What the features cannot see.** The data contain no air-traffic-control programs, crew schedules or maintenance events, which cause many delays and are not observable from the schedule, weather and previous flight alone.
- **Scope.** Targets are departures from the 30 busiest airports, and the label is departure delay only; the results say nothing about smaller airports, arrival delay or how long a delay will be.
- **Diverted and cancelled flights.** Cancelled flights are excluded from the targets as the brief requires. A model used in practice would also have to deal with flights that are later cancelled.
