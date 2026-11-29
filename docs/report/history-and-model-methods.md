# Historical delay features and model evaluation

## Historical delay rates

For a flight scheduled to leave at 03:00 UTC on February 10, the six-hour prediction is made at 21:00 UTC on February 9. Its history ends at 00:00 UTC on February 9. A flight departing at noon on February 9 therefore contributes to the following day's history. This completed-day rule lets flights predicted on the same UTC date share an auditable cutoff.

During development, G2 counts actual departures during the 90 days preceding that cutoff. A departure delayed by at least 15 minutes counts as late. We group the counts four ways: by carrier, origin, directional origin–destination route, and carrier plus origin plus scheduled UTC departure hour. The inputs cover the full flight network, including flights outside the target airports.

For a group with *n* departures and *L* late departures, its estimated late rate is *(L + 50p) / (n + 50)*, where *p* is the network late rate over the same window. An unseen route inherits the network rate. When the entire window is empty, the feature is missing. The historical baseline uses training-fold prevalence in that case.

For the May 2–June 30, 2024 holdout, G2 uses one snapshot frozen at the April 30 development cutoff (23:59:59 UTC). Both the group counts and their network prior use the final 90-day development window. Each test flight looks up its own group in that snapshot. Later departures cannot change those rates.

## Model setup

The majority baseline assigns the training late rate to every flight. The historical baseline scores each flight with its carrier–origin–hour rate. These baselines let us distinguish the value of a simple history lookup from the additional information learned by the fitted models.

The decision tree tunes depth, minimum leaf size and cost-complexity pruning strength. The random forest varies the number of trees, tree depth and minimum leaf size, and considers the square root of the feature count at each split. No model reweights classes, so predicted probabilities stay comparable for the Brier score and calibration. Both use ordinal codes for categorical predictors. Logistic regression uses standardized numeric values, median imputation with missingness indicators and one-hot categorical features. Its PCA variant uses the same preprocessing and applies PCA before regression. Each fit learns transforms exclusively from that fold's training rows.

## Tuning and evaluation protocol

The planned comparison scores each model at six hours and one hour before departure. Four expanding training windows precede the January through April 2024 validation months, with a one-day gap before each validation month. At each checkpoint, Optuna selects settings by the mean validation average precision across the four months, using seed 0 and a weekly stratified 5% development sample, so each trial scores that sample's validation flights. Tunable models receive 10 trials: five seeded random trials, then five guided by Optuna's TPE sampler. The two fixed baselines each need one evaluation.

The final development benchmark uses three seeds per model and checkpoint. Every model trains on at most 200,000 time-stratified training rows per fold, and each validation month is scored on all of its flights. The runner reports ROC-AUC, average precision (PR-AUC), Brier score, fit time and the fraction of positive delay minutes captured by the highest-scoring 10% of flights. When identical scores straddle that boundary, their delay minutes contribute in proportion to the available slots.

The decision-tree figure will compare validation average precision across depth and pruning settings. The PCA figure will show cumulative explained variance and compare validation average precision across retained-variance targets (80%, 90% and 95%) against logistic regression without PCA. The selected settings and performance comparisons await the real development runs.
