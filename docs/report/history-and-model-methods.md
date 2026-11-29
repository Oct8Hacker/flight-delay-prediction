# Historical delay features and model evaluation

## Historical delay rates

For a flight scheduled to leave at 03:00 UTC on February 10, the six-hour prediction is made at 21:00 UTC on February 9. Its history ends at 00:00 UTC on February 9. A flight departing at noon on February 9 therefore contributes to the following day's history. This completed-day rule lets flights predicted on the same UTC date share an auditable cutoff.

During development, G2 counts actual departures during the 90 days preceding that cutoff. A departure delayed by at least 15 minutes counts as late. We group the counts four ways: by carrier, origin, directional origin–destination route, and carrier plus origin plus scheduled UTC departure hour. The inputs cover the full flight network, including flights outside the target airports.

For a group with *n* departures and *L* late departures, its estimated late rate is *(L + 50p) / (n + 50)*, where *p* is the network late rate over the same window. An unseen route inherits the network rate. When the entire window is empty, the feature is missing. The historical baseline uses training-fold prevalence in that case. At the start of the data window, a few on-time departures can yield a zero network prior. This is a cold-start limitation.

For the May 2–June 30, 2024 holdout, G2 uses one snapshot frozen at the April 30 development cutoff (23:59:59 UTC). Both the group counts and their network prior use the final 90-day development window. Each test flight looks up its own group in that snapshot. Later departures cannot change those rates.

## Model setup

The majority baseline assigns the training late rate to every flight. The historical baseline scores each flight with its carrier–origin–hour rate. These baselines let us distinguish the value of a simple history lookup from the additional information learned by the fitted models.

The decision tree tunes depth, minimum leaf size and cost-complexity pruning strength. The random forest varies the number of trees, tree depth and minimum leaf size, and considers the square root of the feature count at each split. No model reweights classes, so predicted probabilities stay comparable for the Brier score and calibration. Both use ordinal codes for categorical predictors. Logistic regression uses standardized numeric values, median imputation with missingness indicators and one-hot categorical features. Its PCA variant uses the same preprocessing and applies PCA before regression. Each fit learns transforms exclusively from that fold's training rows.

## Tuning and evaluation protocol

The benchmark scores each model at six hours and one hour before departure. Four expanding training windows precede the January through April 2024 validation months, with a one-day gap before each validation month. At each checkpoint, Optuna selects settings by the mean validation average precision across the four months, using seed 0 and a weekly stratified 5% development sample, so each trial scores that sample's validation flights. Each tunable model receives five seeded random trials and five guided by Optuna's TPE sampler. The two fixed baselines each need one evaluation.

The final development benchmark uses three seeds per model and checkpoint. Every model trains on at most 200,000 time-stratified training rows per fold, and each validation month is scored on all of its flights. The runner reports ROC-AUC, average precision (PR-AUC), Brier score, fit time and the fraction of positive delay minutes captured by the highest-scoring 10% of flights. When identical scores straddle that boundary, their delay minutes contribute in proportion to the available slots.

## Decision-tree depth and pruning

The selected tree has maximum depth **9**, at least **25 flights per leaf**, and cost-complexity pruning strength **3.57 × 10⁻⁵** at both checkpoints. This joint setting gave the best mean validation PR-AUC of the ten trials at each checkpoint, **0.4733** at 6h and **0.6918** at 1h. Final development CV gave **0.4706** and **0.6860**, respectively. The tuned random forest used 150 trees, a maximum depth of 16, and a minimum of 13 flights per leaf at both horizons. Its corresponding CV PR-AUC was **0.5151** and **0.7134**.

The sensitivity figure uses the April 2024 fold from the same 5% tuning sample, with 200,000 training flights and 18,879 validation flights per horizon. The depth sweep holds the leaf minimum and pruning strength fixed. The pruning sweep holds depth and leaf minimum fixed and uses candidates from the training tree's cost-complexity path. This isolates the effect of each control within one month.

Increasing the depth cap from 3 to 9 raised April PR-AUC from **0.406 to 0.481** at 6h and from **0.600 to 0.693** at 1h. Depth 12 added just 0.006 and 0.002, respectively, in this sensitivity check. At depth 9, the selected pruning strength reduced the leaf count from **280 to 138** at 6h and **343 to 145** at 1h. PR-AUC stayed close to the unpruned value at both checkpoints. The four-fold search determined the final settings.

## PCA and explained variance

PCA is fitted after numeric standardization and categorical encoding. The cumulative variance curve uses training data from the same April fold as the tree diagnostics. The performance panel compares logistic regression with and without PCA on the same validation flights. Both variants use the same regularization strength within each checkpoint for this sensitivity check.

| Variance target | Principal components at each checkpoint | April PR-AUC, 6h | April PR-AUC, 1h |
| --- | ---: | ---: | ---: |
| 80% | 24 | 0.4340 | 0.6088 |
| 90% | 34 | 0.4489 | 0.6255 |
| 95% | 43 | 0.4617 | 0.6630 |
| Without PCA | — | 0.4690 | 0.6752 |

Retaining 43 components closed much of the gap to plain logistic regression. In this fold, keeping 80% of feature variance lost more predictive information, particularly at 1h.

The separately tuned PCA pipeline selected **95% retained variance** at both horizons. The official four-fold CV comparison gave PR-AUC of **0.4519 with PCA and 0.4552 without PCA** at 6h, and **0.6611 with PCA and 0.6714 without PCA** at 1h. These results support keeping the plain logistic regression when validation PR-AUC is the priority.
