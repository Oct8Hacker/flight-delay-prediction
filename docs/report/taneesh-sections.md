# Airport congestion, boosting models, and additional analyses

## Airport congestion (G3)

Recent airport activity can help predict whether a departure will leave the gate at least 15 minutes late. For each target flight, we compute five features at its origin airport using a three-hour lookback at checkpoint *T*. All times are in UTC. The target flight itself is excluded from the counts and delay summaries. Departure and arrival events are included when their actual event times fall in *(T − 3h, T]*. [Congestion implementation and column audit](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/features/congestion.py)

| Feature | Calculation |
| --- | --- |
| Recent departure count | Number of other flights that actually departed the origin airport during the window. |
| Mean departure delay | Mean signed gate departure delay, in minutes, among those flights. Early departures contribute negative values. |
| Late departure share | Fraction of those flights departing at least 15 minutes after schedule. |
| Late inbound arrival share | Fraction of eligible arrivals into the target airport that reached the gate at least 15 minutes late. Arrival records must have valid scheduled and actual departure-to-arrival order. |
| Overdue departure count | Number of other flights scheduled to depart the origin in *[T − 3h, T)* whose departure had yet to be observed at *T*. |

The counts are zero when no flights meet the relevant conditions. The mean and delay shares are missing when there are no eligible events. For the overdue count, we retain scheduled flights from the raw schedule, including cancelled legs. The final cancellation flag would reveal information that may have become available after *T*. Since BTS does not record cancellation announcement times, the overdue count can include flights that operations staff already knew were cancelled. It measures scheduled departures with no observed departure by the checkpoint. [Feature audit](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/reports/tables/column_audit.md)

## Boosting models

We benchmark five boosting classifiers using the same audited predictors, chronological validation folds, and late-departure label. AdaBoost builds a sequence of weak classifiers and increases the weight of training examples it misclassifies. The other four methods build trees in stages to improve the ensemble’s objective. [Model implementations](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/models/registry.py)

| Model | Implementation and tuning |
| --- | --- |
| AdaBoost | Tune the number of weak learners and learning rate. |
| Scikit-learn gradient boosting | Tune the number of trees, learning rate, and maximum tree depth. |
| XGBoost | Use histogram-based splitting and native categorical support. Tune tree count, learning rate, and maximum depth, with row and column sampling fixed at 0.8. |
| LightGBM | Use native categorical support. Tune tree count, learning rate, and maximum leaf count. |
| CatBoost | Use native categorical handling. Tune the number of iterations, learning rate, and tree depth. |

AdaBoost and scikit-learn gradient boosting use ordinal encoding for categorical inputs and median imputation with missingness indicators for numeric inputs. Their preprocessing is fitted on each training fold. XGBoost and LightGBM preserve categorical columns using category levels from their training fold. CatBoost passes category labels directly, with a separate label for missing categories. [Hyperparameter search spaces](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/models/spaces.py)

Hyperparameters are selected separately at 6h and 1h. Optuna runs ten trials per fitted model and checkpoint on a 5% week-stratified sample of development data, choosing the setting with the highest mean validation PR-AUC across the four chronological folds. Each model fit is capped at 200,000 training flights using week-stratified sampling. Benchmark cross-validation scores every validation flight and repeats each fit with seeds 0, 1, and 2. [Benchmark configuration](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/configs/default.yaml) · [Tuning script](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/scripts/tune.py)

## Development benchmark results

Values are mean ± sample standard deviation across four validation folds and three seeds per checkpoint. The project computes PR-AUC using average precision. [Combined CV results](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/reports/tables/cv_raw.csv) · [Metric implementation](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/evaluate.py)

| Model | 6h ROC-AUC | 6h PR-AUC | 1h ROC-AUC | 1h PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| AdaBoost | 0.729 ± 0.008 | 0.477 ± 0.041 | 0.826 ± 0.006 | 0.677 ± 0.038 |
| Scikit-learn gradient boosting | 0.754 ± 0.007 | 0.518 ± 0.045 | 0.843 ± 0.007 | 0.712 ± 0.035 |
| XGBoost | 0.754 ± 0.009 | 0.519 ± 0.044 | 0.846 ± 0.007 | 0.718 ± 0.037 |
| LightGBM | 0.755 ± 0.009 | 0.523 ± 0.043 | 0.847 ± 0.007 | 0.720 ± 0.037 |
| CatBoost | 0.758 ± 0.009 | 0.527 ± 0.044 | 0.849 ± 0.007 | 0.723 ± 0.037 |
| Historical-rate baseline | 0.664 ± 0.015 | 0.330 ± 0.040 | 0.664 ± 0.015 | 0.331 ± 0.040 |
| Majority baseline | 0.500 ± 0.000 | 0.209 ± 0.032 | 0.500 ± 0.000 | 0.209 ± 0.032 |

CatBoost led the boosting models by mean ROC-AUC and PR-AUC at both checkpoints. LightGBM and XGBoost were close, with mean PR-AUC within 0.008 of CatBoost at 6h and within 0.006 at 1h. All five boosting models scored higher at 1h. For scikit-learn gradient boosting, mean PR-AUC rose from 0.518 to 0.712 and mean Brier score fell from 0.136 to 0.102. The historical-rate baseline’s mean PR-AUC remained close to 0.33 at both checkpoints. These are development results from models tuned separately at each checkpoint.

## Final holdout results

The May 2–June 30, 2024 holdout included 768,541 flights at each checkpoint and had an observed late rate of 27.74%. CatBoost led the holdout in mean ROC-AUC and PR-AUC at both checkpoints. Its PR-AUC was 0.6016 ± 0.0009 at 6h and 0.7883 ± 0.0001 at 1h. Scikit-learn gradient boosting reached 0.5935 ± 0.0007 at 6h and 0.7820 ± 0.0002 at 1h. The historical-rate baseline had PR-AUC of 0.4362 at both checkpoints. The means and sample standard deviations are over three seeds. [Full holdout benchmark](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/tables/results_test.md) · [Holdout run record](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/LOCK)

## Additional analyses

### Feature-group contribution

At both benchmark checkpoints, the feature ladder refits each applicable model on cumulative groups. It starts with schedule (G1), then adds historical delay rates (G2), airport congestion (G3), weather (G4), and aircraft rotation (G5). Within a checkpoint, the ladder fixes the model settings, validation flights, folds, and seeds across the comparison. The majority baseline appears at every step, and the historical-rate baseline enters when G2 becomes available. The change from G2 to G3 measures the extra predictive value of the congestion features given schedule and history. Its size can depend on the model, checkpoint, and order of feature groups. [Feature ladder implementation](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/analysis/ladder.py)

### Sensitivity to prediction lead time

The lead-time analysis compares 12h, 6h, 3h, 1h, and 30min. Each run uses the same development flights, labels, folds, seeds, and predictor columns across lead times, with features rebuilt using the information available at each checkpoint. The analysis keeps one set of tuned hyperparameters per model across all horizons. The default reference uses the 6h settings. This design tests how prediction quality changes as the available information changes. [Lead-time implementation](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/analysis/time_curve.py)

### Calibration

The holdout calibration analysis averages each flight’s probabilities across seeds for each model and checkpoint. It groups the probabilities into equal-width bins, then compares each occupied bin’s mean predicted probability with the fraction of flights that actually departed late. For example, a well-calibrated group with a mean predicted probability of 0.30 should have a late rate close to 30%. The Brier score is the mean squared error between the probability and the binary outcome. Lower values are better. [Calibration implementation](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/analysis/calibration.py)

CatBoost had the lowest Brier score on the seed-averaged probabilities at both checkpoints, with 0.1604 at 6h and 0.1149 at 1h. LightGBM was close at 0.1607 and 0.1152. CatBoost underpredicted the observed delay frequency in all ten bins at each checkpoint. Across all flights, its mean predicted probability was 24.90% at 6h and 26.60% at 1h, compared with an observed delay rate of 27.74%. The overall underprediction narrowed from 2.84 to 1.14 percentage points at the later checkpoint. [6h calibration plot](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/calibration_T6h.png) · [6h CSV](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/calibration_T6h.csv) · [1h calibration plot](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/calibration_T1h.png) · [1h CSV](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/calibration_T1h.csv)

### Deliberate-leak check

A development-only diagnostic refits the same model with and without one extra feature, the scheduled previous leg’s eventual arrival delay. The added value is deliberately available even when that arrival occurs after the prediction checkpoint. Both variants use the same folds, seeds, and settings. The comparison measures how future information can affect validation scores and records how many validation flights received a value observed after their checkpoint. [Deliberate-leak check](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/scripts/run_leak_canary.py)

### Subgroup performance and SHAP

The holdout runner scores model performance by week, departure airport, carrier, local departure hour, and available weather indicators. Sample counts and actual delay rates provide context for comparing groups. It also computes SHAP for the model selected by development PR-AUC at each checkpoint, ranking features by their mean absolute contribution on the scale reported by the explainer. The ranking describes the fitted model’s behavior. [Holdout analysis pipeline](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/scripts/run_test.py)

Among flights scheduled in the 06:00 local hour, 8.65% departed late (38,261 flights), and CatBoost’s PR-AUC was 0.214 at 6h and 0.279 at 1h. For the 18:00 local hour, 40.51% departed late (46,302 flights), and PR-AUC was 0.666 at 6h and 0.851 at 1h. ROC-AUC was also higher in the evening slice at both checkpoints, from 0.651 in the morning to 0.720 in the evening at 6h and from 0.656 to 0.861 at 1h. The large difference in late rates matters when comparing PR-AUC across slices. [6h slice results](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/slices_T6h.csv) · [1h slice results](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/slices_T1h.csv)

Tree SHAP used 20,000 holdout flights per checkpoint. The historical delay rate for the carrier, origin, and scheduled departure hour ranked first at 6h. Inbound slack ranked first at 1h, followed by whether the aircraft’s previous leg had arrived by the checkpoint. The overdue departure count was the highest-ranked congestion feature at both horizons. It ranked third overall at 6h and fifth at 1h by mean absolute SHAP value. The feature ladder will test whether adding the congestion group improves validation performance. [6h SHAP figure](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/shap_catboost_T6h.png) · [6h SHAP data](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/shap_catboost_T6h.csv) · [1h SHAP figure](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/shap_catboost_T1h.png) · [1h SHAP data](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/test/shap_catboost_T1h.csv)

### Delay minutes captured at 10% (DMC@10)

This supplementary metric measures the share of all positive departure-delay minutes accounted for by the highest-scored tenth of flights. Flights tied at the selection boundary contribute proportionally. In development CV, CatBoost captured on average 35.9% of delay minutes at 6h and 49.9% at 1h. The constant-score majority baseline captured 10.0% at both checkpoints. This measures the concentration of delay minutes among flights prioritized by predicted risk. [Metric calculation](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/src/flightdelay/evaluate.py) · [Combined CV results](https://github.com/Oct8Hacker/flight-delay-prediction/blob/1971304ba53a0a61a6403226fb559fcd9d03350c/reports/tables/cv_raw.csv)

On the holdout, LightGBM led DMC@10 at 6h with 32.68% of delay minutes captured. PCA logistic regression led at 1h with 45.56%, close to CatBoost at 45.48%. Model rankings therefore varied with the metric used. [Full holdout benchmark](https://github.com/Oct8Hacker/flight-delay-prediction/blob/5333ecb9fe5944f36f0f33f1a5c8740b24bf812e/reports/tables/results_test.md)
