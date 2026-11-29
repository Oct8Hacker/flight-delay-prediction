# Split model training across five laptops

Run Task 12 in parallel. Each owner tunes and cross-validates every assigned model at both the 6-hour and 1-hour prediction checkpoints on the same laptop.

## Assignments

| Owner | Model IDs for both checkpoints | Expected CV rows | Workload |
| --- | --- | ---: | --- |
| Om Aghera (`OmAghera`) | `majority`, `hist_rate`, `decision_tree`, `xgboost`, `catboost` | 120 | Two fixed baselines, the decision tree, and two native boosters. Om has the team's verified RTX 4060. |
| Taneesh Bhojawala (`Taneesh-Bhojawala`) | `sklearn_gb` | 24 | The slowest CPU fit in the local timing sample gets a laptop to itself. |
| Tanuj Shah (`TanujShah18`) | `adaboost` | 24 | The other slow sequential boosting model gets a laptop to itself. |
| Hrishabh Sharma (`coDEmaVEriCK06`) | `random_forest`, `lightgbm` | 48 | Run the forest with the multicore default from PR #31. |
| Aryan (`Oct8Hacker`) | `logreg`, `pca_logreg` | 48 | Run the two linear models and combine and validate the five handoffs. |

Run the five assignments concurrently. On the 40,000-row timing sample, scikit-learn Gradient Boosting and AdaBoost took about 22 s and 11 s per fit, respectively. Model counts are a poor proxy for runtime. The plan puts each of the two slow sequential models on its own laptop and groups faster jobs. Exact finish times depend on each laptop and the selected hyperparameters. The scikit-learn Gradient Boosting job is the likely bottleneck. If another laptop has materially faster CPU performance, assign that whole model to it before starting.

### Om’s previous run

Om completed both fixed baselines and all 25 decision-tree trials at 6 hours. He also completed one random-forest trial across the four folds, and stopped during the second trial. The 1-hour tuning run had yet to start. This was an earlier run with the 15% tuning sample and 25-trial budget. Its artifacts are archived outside the repository and excluded from the official benchmark. Om retains the baselines and decision tree in the new allocation. Hrishabh owns the complete new random-forest run.

## Shared run configuration

- Use the same revision containing [PR #31](https://github.com/Oct8Hacker/flight-delay-prediction/pull/31) and the same two feature Parquets from Task 10. Record the revision and confirm the input file hashes before running.
- Use the 5% week-stratified tuning sample, 10 trials per tunable model, and seeds `0, 1, 2` for CV. The two baselines each use one trial. Use January through April 2024 as the four chronological validation months with a one-day gap.
- For CV, use up to 1 million rows from each training fold and predict on its full validation month. Keep the May–June holdout reserved for the final test.
- The commands below use the repository's device defaults. Om's RTX 4060 is available for a separately agreed XGBoost and CatBoost GPU run. Record the device if used and apply it consistently during tuning and CV. Treat the local 40,000-row timings as a guide to relative cost.

## Run and hand off

1. Install the project dependencies and place `features_T6h.parquet` and `features_T1h.parquet` in `data/processed/` on each designated laptop.
2. Run tuning followed by CV at each checkpoint. Repeat `--model` for every ID in your row. For example, Taneesh runs:

   ```sh
   python scripts/tune.py --checkpoint 6 --model sklearn_gb
   python scripts/run_cv.py --checkpoint 6 --model sklearn_gb
   python scripts/tune.py --checkpoint 1 --model sklearn_gb
   python scripts/run_cv.py --checkpoint 1 --model sklearn_gb
   ```

3. Hand over the model-specific `configs/tuned/<model>_T<h>h.json` files and your local `reports/tables/cv_raw.csv` with the commit, devices, and input hashes. Each model should have two settings files and 24 CV rows. Keep local tuning databases for trial diagnostics and figures.
4. Aryan combines the five CSVs by `(checkpoint, model, fold, seed)`. Check that the combined output has 22 settings files and 264 unique CV rows. Share the decision-tree and PCA study data with Om for the report figures.
5. Once the benchmark and holdout analysis code are ready, Aryan runs the existing one-time holdout command. The current runner does its own final refits centrally under its test lock. The per-laptop assignments above cover tuning and CV.
