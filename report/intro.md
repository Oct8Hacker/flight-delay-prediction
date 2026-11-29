Flights leave on a schedule, but about one in five US departures leaves the gate at least 15 minutes late, and delays spread: a late aircraft makes its next flight late, and a congested airport slows every departure. This project builds a system that, at a fixed moment before a flight's scheduled departure, predicts whether it will leave at least 15 minutes late, using only information that would really be known at that moment, and measures how much of the delay can be predicted from which kind of information.

**Task.** Binary classification: LATE = 1 if the actual gate departure is at least 15 minutes after the scheduled departure, the threshold used by the US Department of Transportation for on-time statistics. Cancelled flights are excluded; diverted flights left the gate and are kept.

**Checkpoints.** Every prediction is made at a checkpoint T before the scheduled departure, and two checkpoints are run with the same pipeline and protocol:

- **T − 6 h:** the planning view, e.g. the night before or the morning of a flight, when airlines adjust crews and gates. Most of what happens to the aircraft that day is not known yet.
- **T − 1 h:** the gate view, when passengers can still be warned. By then the aircraft's previous flight has usually departed or landed.

The difference between the two shows how much of the predictable signal only arrives in the last hours.

**Scale.** 10.3 million flights from January 2023 to June 2024; 6.6 million departures from the 30 busiest US airports are the prediction targets, described by 44 features in five groups (schedule, history, congestion, weather, aircraft rotation). Eleven models are compared under one time-based protocol, and the final test period of 768,541 flights (2 May to 30 June 2024) was scored once.

**Main findings.**

- The best model, CatBoost, reaches a test ROC-AUC of 0.761 at T − 6 h and 0.858 at T − 1 h (PR-AUC 0.602 and 0.788, against a late rate of 27.7%).
- Moving the checkpoint from six hours to one hour improves every model far more than switching between models does, and the SHAP analysis traces this to the status of the aircraft's previous flight.
- The five tree ensembles perform almost identically; PCA does not help logistic regression.
- Test scores are close to cross-validation, with probabilities running slightly low because the summer test months had more late flights than the training data.
