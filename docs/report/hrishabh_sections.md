# Report sections: checkpoint rule, column audit, leak checks, G5 rotation features

Author: Hrishabh Sharrma. Draft.

## 1. The checkpoint rule

Each prediction is made at a checkpoint T, defined per flight in UTC as

    T = sched_dep_utc − h,

where sched_dep_utc is the scheduled departure converted from origin-local time to UTC, and h is the lead time in hours. The benchmark models are trained and evaluated at h = 6 (roughly "the morning of", when plans are made) and h = 1 (at the gate, when the inbound aircraft's status is usually known). The time-to-departure analysis adds h = 12, 3 and 0.5, so the full set of checkpoints is 12, 6, 3, 1 and 0.5 hours. Every leak test runs at all five, so a feature that is safe at 6 h but leaks at 0.5 h would still be caught.

A feature may use only information that was available at T. We split this information into three kinds.

1. The published schedule and the calendar (carrier, route, scheduled times, distance, holidays). These are fixed long before any checkpoint, so they are available at every T.
2. Events that actually happened by T. Another flight's outcome, such as its departure delay, counts as known only if that flight's actual time is at or before T (actual_dep_utc ≤ T for departure outcomes, actual_arr_utc ≤ T for arrival outcomes). Its scheduled time does not matter. A flight scheduled to leave at T − 30 min that is still at the gate at T has no observed delay at T. All that is known is that it is already at least 30 minutes late. A weather observation counts as known when its observation time is at or before T.
3. Statistics and fitted transforms. Long-run rates, encodings, scalers and similar quantities are fitted on development data only and frozen for the test period. Recent observations, such as the previous leg of the same aircraft or the last few hours at an airport, are different: they may use test-period flights that had completed before T, because a deployed system would have seen them.

The boundary is inclusive: an event at exactly T is visible, and an event one minute later is not. The tests check both sides of this boundary.

## 2. Column audit

### 2.1 The four types

Every input column and every engineered feature appears in a single column audit table (reports/tables/column_audit.csv and .md). Each column is assigned one of four types, together with its source and a one-line justification.

| Type | Meaning | Examples |
|---|---|---|
| known-in-advance | Fixed by the published schedule or the calendar before any checkpoint | carrier, origin, dest, CRSDepTime, distance, scheduled block time |
| observed-by-T | An event that actually happened at or before T. Features of this type carry an as-of timestamp that is checked against T (Section 3) | another flight's actual departure, a METAR issued before T |
| static | Reference data, or statistics fitted on development data only and frozen for the test period | airport time zones, weather-station mapping, fitted rates and encodings |
| outcome-like | This flight's own outcome, or any value with no timestamp. Never a feature | DepDelay, ArrDelay, Cancelled, Diverted, the LATE label |

The purpose of the audit is to answer the question "when does this value become known?" once per column, in one place that can be reviewed. Leaks often enter through columns that look harmless, such as a delay-cause field already present in the raw file.

### 2.2 How feature groups register their columns

Each feature group (G1 to G5) declares its own audit rows in its builder module, as a list named GX_AUDIT_ROWS (for example G5_AUDIT_ROWS in features/rotation.py). Each row gives the column, its source, its type and its justification. The audit module reads these lists directly from the builder modules every time it runs, so it never works from a stale copy. It enforces three rules:

- every row has one of the four types and a non-empty justification;
- a group may only register columns with its own prefix (g5_ for G5);
- the dataset build refuses any feature that has no audit row, and any feature whose audit type is outcome-like.

The second of these rules ensures that one group cannot claim another group's columns. The third ensures that the audit cannot drift out of date: adding a feature without classifying it stops the build. The table is regenerated with python -m flightdelay.audit.

### 2.3 Outcome-like columns that are not read

The BTS file contains many columns that describe what happened to the flight itself. We do not read them at all. They are still listed in the audit, so that the table shows they were considered and explains why they were excluded.

| Columns | Why they are excluded |
|---|---|
| DepDelayMinutes, DepDel15, DepartureDelayGroups | Restatements of this flight's departure delay. DepDel15 is the label itself |
| TaxiOut, WheelsOff, WheelsOn, TaxiIn | Measured after pushback |
| ArrTime, ArrDelayMinutes, ArrDel15, ArrivalDelayGroups | This flight's arrival outcome |
| ActualElapsedTime, AirTime | Known only after arrival |
| CarrierDelay, WeatherDelay, NASDelay, SecurityDelay, LateAircraftDelay | Delay causes, assigned after the flight. LateAircraftDelay is the quantity that G5 estimates without looking ahead |
| FirstDepTime, TotalAddGTime, LongestAddGTime | Gate-return details, recorded after the event |
| CancellationCode, DivAirportLandings | Cancellation and diversion details. BTS gives them no timestamp |

Five more outcome-like columns are read, but only for specific purposes: DepTime, DepDelay, ArrDelay, Cancelled and Diverted. DepDelay produces the label, and for other flights it supplies the event time actual_dep_utc = sched_dep_utc + DepDelay. ArrDelay plays the same role for arrivals. DepTime is not used at all, because rebuilding the actual time from the delay avoids errors at midnight rollover. Cancelled and Diverted are discussed in Section 3.3.

### 2.4 Tail_Number: justification and limitation

Tail_Number is classified as known-in-advance. Airlines plan aircraft assignments ahead of time, and most flights keep the aircraft they were assigned, so the tail number largely reflects the published plan. G5 depends on this: it uses the tail number to link a flight to the same aircraft's earlier legs.

The limitation is that BTS records the aircraft that actually flew, not the aircraft that was planned. When an airline swaps aircraft on the day of operation, often in response to the very delays we are trying to predict, the recorded tail reflects a decision made after T. The rotation links can therefore carry future information, and neither leak check can detect it, because the tail column has no event time. For example, a swap often replaces a late planned aircraft with an on-time one, which could make G5 look weaker; other swaps could bias it the other way, so the sign is unknown. BTS does not record the planned aircraft, so neither the swap rate nor its effect can be measured from these data. We therefore state it as an unquantified limitation.

At each checkpoint, the G5 ablation (`scripts/analysis/g5_checkpoint_ablation.py`) runs every development fold from `make_splits` with every configured seed. It reports ROC-AUC, PR-AUC and the paired gains from adding G5 as mean ± sample standard deviation across fold–seed pairs. The holdout is excluded from feature building and evaluation. It shows how G5's value changes with lead time. Among development targets, the previous leg had departed by T for 8.61% at 12 h, 24.06% at 6 h, 64.32% at 3 h, 93.92% at 1 h, and 94.51% at 0.5 h (Section 4.6). Section 4.7 reports the paired gains. This comparison is not a measurement of the swap effect: at every checkpoint the gain mixes genuine signal with any swap effect, and the two cannot be separated.

## 3. Leak checks

Two independent automated checks enforce the checkpoint rule. Both live in features/leak.py, and every feature group runs them on its own builder.

### 3.1 The as-of check

Every feature builder returns, alongside each feature gX_name, a column asof__gX_name. It holds the latest source-event time that the value depends on: for example, the previous leg's actual departure time for its departure delay. Features that depend only on the schedule are stamped with a fixed "known in advance" time (1970-01-01). Features that encode the fact that something had not happened yet are stamped with T itself. The check asserts that the as-of time is at or before T on every row. It also fails if a feature has no as-of column, if an as-of column has no matching feature, if the stamp is not a UTC timestamp, or if a value is present without a stamp. A missing stamp is allowed only where the value itself is missing ("no source event, no value").

This check is cheap and runs on the full feature table every time the dataset is built. It also runs once per group inside the build, so a failure names the offending group. Its weakness is that it trusts the builder to report its sources honestly. The asof__ prefix does not match the g1_ to g5_ feature pattern, so the stamps cannot reach a model by mistake, and the build drops them once they have been checked.

### 3.2 The corruption check

The corruption check does not trust the builder. For each sampled target flight i, it takes the event table and scrambles every outcome that happens strictly after T_i. Departure delays and the label become wrong when the departure is after T_i, arrival delays become wrong when the arrival is after T_i, and weather values become wrong when the observation is after T_i. Scrambled timestamps are moved further into the future, never into the past, because moving them before T would make them legitimately visible. The targets' own outcomes are scrambled in the same way. The full feature table is then rebuilt, and row i must be identical to the clean build in every feature and every as-of stamp. If a builder reads anything from after T, through any code path, the scrambled values reach the output and the check fails.

The check also varies which rows exist in the cleaned flights table. A flight that has not departed by T_i may still be cancelled, and a cancellation is not known at T, so the check drops about half of the cleaned rows not yet departed by T_i and adds as many synthetic not-yet-departed copies, scheduled and departing after T_i; rows of the raw schedule, which is known in advance, are never varied. This closed a gap found in review: a builder that counted or chose rows in the cleaned table, such as departures scheduled in the next hour, leaked cancellations even though its as-of stamps looked correct, and it now fails the check.

Because each checked target requires one full rebuild, the check runs on a sample: a fixed number of random targets plus, always, a stratified set of awkward cases that a random sample could miss. These are flights with a missing tail, the first leg of an aircraft's local day, departures between 00:00 and 03:59 local time, and flights on daylight-saving transition days. The end-to-end version (test_end_to_end_leak) runs the check on the combined G1 to G5 table at all five checkpoints, in three passes: corrupted cleaned flights (rows varied as well as values), corrupted raw schedule (values only, rows fixed because they are known in advance), and corrupted weather. The real-data checks ran at all five checkpoints. Event windows below are UTC, with the end date excluded. Eligible targets are the flights available for the check. The as-of check covered every eligible target, and each corruption rebuild tested one sampled target against one corrupted input source.

| Case | Event window | Eligible targets per checkpoint | Completed corruption rebuilds |
|---|---|---:|---:|
| January smoke | Jan 8 to Jan 22, 2024 | 2,112 departures on Jan 20 UTC from ATL, ORD, and DEN | 684 |
| March DST | Mar 4 to Mar 12, 2024 | 2,479 departures on Mar 10 local time from ATL, ORD, and DEN | 744 |
| April G2 full history | 90 completed UTC days for each cutoff, Jan 15 to Apr 14 or Jan 16 to Apr 15, 2024 | 13,170 departures on Apr 15 UTC from the top 30 origins | 20 |

The January and March checks covered the combined G1–G5 table and separately corrupted cleaned flights, raw schedule, and weather. The March total includes 12 supplemental rebuilds that completed coverage of all four early-morning flights at every checkpoint and for each input source. April used cutoff days Apr 14 and Apr 15 and tested G2 against its full history. Each focused rebuild corrupted cleaned-flight events, using an event extract from Jan 15 through Apr 16 UTC that included departures after the sampled checkpoints. The April check also matched 263,400 saved rates against direct counts and 263,400 as-of stamps against the latest eligible network departure. All three cases passed.

### 3.3 Why both, and what cannot be checked

The two checks fail in different ways, so each covers the other's blind spot. The as-of check catches a builder that reports a source time after T, and it covers every row, but it relies on that report being correct. The corruption check catches a builder that silently reads future data whatever it reports, but it covers only the sampled rows, and it scrambles only the outcome columns it has been told about. A future-dependent value in any other column would pass through unchanged. The column audit is the third line of defence against that case. The dataset build refuses any feature that has no audit row and any feature classified as outcome-like, so every column a model sees has been reviewed for when it becomes known. Together the three mechanisms make a leak much less likely to go unnoticed, but none of them is a proof on its own.

Some outcomes cannot be checked against T at all. BTS gives no timestamp for a cancellation or a diversion, so there is no way to show that either was known by T. We therefore treat both flags as never known. No builder may read the cancelled or diverted flag of any flight, and actual times are never changed because of them: a leg's departure and arrival enter features only through their own timestamps. In particular, a cancelled flight keeps its departure time when BTS records one, which happens when the aircraft pushed back before the flight was cancelled. The pushback was observable when it happened, whereas blanking the departure time would use the cancellation, which is not known at T. A cancelled flight with no recorded departure has simply not departed by T. Likewise, a diverted flight has an arrival time only when BTS reports that it reached its scheduled destination (DivArrDelay); otherwise it is departed but never arrived. To enforce this, the corruption check scrambles these two flags on every row, whatever the time, so any builder that reads them is flagged. The column audit also lists both as outcome-like, so the build would refuse them as features. Finally, the tail-swap effect in Section 2.4 cannot be detected by any of these mechanisms, because the tail number has no event time. It remains an unquantified limitation.

### 3.4 Evidence: deliberate breakages are caught

For each check we wrote leaky builders on purpose and confirmed that the check rejects them, while the honest version of the same builder passes on the same data. All of these tests run in CI on synthetic flights, which include a DST day, a 2400 departure, missing tails and diverted legs. GitHub CI ran `pytest -q` on the merged dataset baseline (`dc866571dc4fd0cd97055f4dbc430a23fcfe168a`) and reported 366 passed and 1 skipped.

| Deliberate breakage | Caught by | Test |
|---|---|---|
| Previous leg's arrival delay with no ≤ T check | as-of check | test_asof_check_passes_honest_and_catches_unmasked_prev_leg |
| Previous leg's departure delay with no ≤ T check | corruption check | test_corruption_catches_unmasked_prev_leg |
| Feature equal to the target's own departure delay | corruption check | test_corruption_catches_target_own_outcome |
| Weather lookup that takes the next observation instead of the last | corruption check | test_corruption_works_for_weather_events |
| Previous leg chosen among non-cancelled flights only | corruption check (cancelled flag scrambled) | test_corruption_flags_reading_cancelled_of_other_flights |
| Previous leg's diverted flag exposed as a feature | corruption check (diverted flag scrambled) | test_corruption_flags_reading_diverted |
| Leak present only on rows with a missing tail | corruption check, edge-case strata alone (no random sample) | test_edge_cases_are_always_checked |
| Builder that reads weather 2 h past T | as-of check inside the dataset build | test_leaky_builder_is_refused |
| Builder that returns no as-of stamps | dataset build refuses it | test_missing_asof_stamps_are_refused |
| Feature with no audit row | dataset build refuses it | test_unaudited_feature_is_refused |
| Feature whose audit type is outcome-like | dataset build refuses it | test_outcome_like_feature_is_refused |

The development-only leakage canary tested the effect of adding one feature to the clean baseline. The added feature used the previous leg's arrival delay without the ≤ T check. Both variants used the same training and validation rows, labels, LightGBM settings, and seeds. The holdout was untouched.

The table reports PR-AUC and the paired difference (canary minus clean) as mean ± sample standard deviation across 12 fold–seed pairs per checkpoint. Future-arrival coverage counts validation rows where the added feature used an arrival after T. Each row is counted once across the four folds.

| Hours before departure | Validation rows using a future arrival | Clean PR-AUC | Canary PR-AUC | Paired PR-AUC gain |
|---:|---:|---:|---:|---:|
| 6 | 1,120,791 / 1,437,540 (77.97%) | 0.534915 ± 0.042330 | 0.764878 ± 0.030559 | +0.229963 ± 0.012816 |
| 1 | 426,876 / 1,437,540 (29.69%) | 0.728231 ± 0.036411 | 0.772154 ± 0.031243 | +0.043922 ± 0.005265 |

## 4. G5 rotation features

### 4.1 Motivation

A late inbound aircraft is a leading cause of departure delay. It is also the easiest feature to leak. The previous leg's delay sits in the same table, one row up, but at T that leg may not yet have departed or landed. G5 describes the aircraft's earlier legs exactly as far as they were known at T.

### 4.2 Features

| Feature | Meaning | Audit type |
|---|---|---|
| g5_has_prev_leg | 1 if a previous leg of the same tail exists within the 18 h gap, else 0 | known-in-advance |
| g5_sched_turn_min | Scheduled turnaround: target scheduled departure minus previous leg's scheduled arrival (minutes) | known-in-advance |
| g5_prev_same_station | 1 if the previous leg is scheduled to land at the target's origin. 0 indicates a missing leg between them | known-in-advance |
| g5_prev_departed_by_T | 1 if the previous leg's actual departure is at or before T | observed-by-T |
| g5_prev_dep_delay | Previous leg's departure delay. NaN unless it departed by T | observed-by-T |
| g5_prev_min_delay_by_T | Previous leg's departure delay if it departed by T, otherwise the lower bound max(0, T − previous scheduled departure) | observed-by-T |
| g5_prev_arrived_by_T | 1 if the previous leg's actual arrival is at or before T. A diverted leg counts only if it reached its scheduled destination | observed-by-T |
| g5_prev_arr_delay | Previous leg's arrival delay. NaN unless it arrived by T | observed-by-T |
| g5_inbound_slack_min | Target scheduled departure minus the earliest inbound arrival consistent with what is known at T (minutes) | observed-by-T |
| g5_known_late_inbound | 1 if the slack is negative, meaning that, given what is known at T, the aircraft is expected to arrive after the target's scheduled departure, assuming the scheduled block time. Block times include padding, so some flagged aircraft still arrive in time | observed-by-T |
| g5_prev2_dep_delay | Departure delay of the leg before the previous one, if it departed by T | observed-by-T |
| g5_legs_sched_before | Number of the tail's legs scheduled earlier on the target's origin-local day | known-in-advance |
| g5_legs_flown_by_T | Number of those legs that had actually departed by T | observed-by-T |

The earliest inbound arrival used for the slack is taken from the best information available at T, in order of preference:

1. the actual arrival time, if the previous leg arrived by T;
2. otherwise, the actual departure time plus the scheduled block time, if it departed by T;
3. otherwise, the later of its scheduled departure and T, plus the scheduled block time.

The block time is always the scheduled one, because the actual block time is not known until the leg lands.

### 4.3 Previous-leg logic

Which leg counts as "previous" is decided from the schedule alone, and the schedule is known in advance. For a target flight, the previous leg is the same tail's leg with the latest scheduled departure strictly before the target's. It is found with an as-of merge by tail on the schedule. Ties on scheduled departure are broken deterministically, first by scheduled arrival and then by flight number, and a leg tied with the target is never its own previous leg. What happened to that leg is then read only through actual times at or before T. Its departure delay appears only if it had departed by T, and its arrival delay only if it had arrived by T. The leg before the previous one is taken from the same tail's chain, so it can never come from a different aircraft, and it must itself chain within the gap.

"Today", for g5_legs_sched_before and g5_legs_flown_by_T, means the origin-local date of the target's scheduled departure, not the BTS FlightDate. BTS files a 2400 departure under the previous day, which would otherwise put it on the wrong day.

Flights with a missing tail, including empty or blank strings, are linked to nothing: g5_has_prev_leg = 0 and every other G5 feature is NaN. We treat linking a flight to the wrong aircraft as worse than providing no link. Tail validity itself is decided in the cleaning stage, and G5 applies no format rule of its own.

### 4.4 Handling of cancelled and diverted legs, the 18 h gap and Allegiant tails

Cancelled and diverted legs. The cancelled and diverted flags are never read (Section 3.3); G5 uses only the legs' actual times. A cancelled previous leg with no recorded departure is not departed by T, and its lower-bound delay grows with T in the same way as a leg that is simply late. A cancelled leg that pushed back before it was cancelled keeps that departure time, so once the pushback is at or before T it counts as departed. A diverted previous leg is departed but not arrived, unless BTS reports that it reached its scheduled destination, in which case it arrives at that time. Cancelled legs must stay in the chain. If they were removed, the "previous" leg would silently become the one before. That choice would depend on the cancellation, which is not known at T.

The 18 h gap. A previous leg is accepted only if the target's scheduled departure is at most 18 hours after the previous leg's scheduled arrival (rotation_max_gap_h in the configuration). This keeps overnight links, which matter for the first departure of the morning, while rejecting links across maintenance periods or storage, where the earlier leg says little about the aircraft's current state. The boundary is tested on both sides. An overnight previous leg that landed at a different station is kept, and g5_prev_same_station flags the mismatch.

Allegiant tails. Allegiant Air (carrier G4) reports tail numbers without the leading "N", for example "323NV". The cleaning stage restores the prefix for tails of the form one to four digits followed by up to two letters, so "323NV" becomes "N323NV". Over the study window this restores the tails of 173,359 non-cancelled flights, which would otherwise have received no rotation features. Allegiant is the only carrier whose tails do not start with "N". Its 78 remaining non-registration codes ("SS1" to "SS3") are kept as reported, because they behave like single aircraft: their legs never overlap and form ordinary rotations. Only empty tails become missing. G5's tests include a raw "323NV" tail cleaned and linked end to end.

### 4.5 Dependency on the raw schedule

Keeping cancelled legs in the chain requires the raw schedule, which keeps cancelled and diverted flights, rather than the cleaned flights table, from which cancellations are removed. The cleaning stage writes both from the same BTS rows (schedule.parquet and flights.parquet share flight_id). The raw schedule is now used: the dataset build passes it to G5, which builds the chain from it, and to the congestion group (G3). The features stage fails if the schedule is missing, so the final feature tables are always built with it. Of the 5,849,747 development targets at the top 30 airports (`sched_dep_utc <= dev_end`), 38,471 (0.66%) had a cancelled previous leg. For 1,285 of those targets (3.34%), BTS recorded a pushback for the cancelled previous leg.

One gap remains. A cancelled leg with no tail number cannot be placed in any aircraft's chain. There are 25,678 such legs over the study window, and every schedule row with a missing tail is a cancelled flight. For the next flight of that aircraft, the previous leg is still the one before the cancelled leg, which is the error the raw schedule otherwise removes. This is a limitation of the source data: BTS does not say which aircraft was assigned.

### 4.6 Limitations

- Tail swaps. As discussed in Section 2.4, BTS records the aircraft that actually flew, so same-day swaps may carry future information into the rotation links, and the leak checks cannot detect this. The direction of the bias is unknown, and BTS does not allow it to be measured. It remains an unquantified limitation.
- Coverage at early checkpoints. At long lead times fewer previous legs have been observed by T, so the observed-by-T features are more often missing or zero. The table below gives the share of development targets whose previous leg had departed or arrived by T. This is expected, and the contrast between checkpoints is one of the headline results rather than a defect.
- Missing tails. Flights with a missing tail receive no rotation information, and cancelled legs with a missing tail cannot be chained (Section 4.5). In the development data, 0 of 5,849,747 targets (0.00%) had a missing tail.
- Scheduled block times. The inbound slack uses scheduled block time for legs that are still in the air, so en-route delays or gains after departure are not reflected until the leg lands.
- Single prior chain. Only the previous two legs are used. Delay that propagates from earlier in the day enters only through g5_legs_flown_by_T and the lower-bound delay of a leg that has not yet departed.

A previous leg within the G5 gap was found for 5,615,096 of 5,849,747 development targets (95.99%) at every checkpoint. All percentages below use the full development target count.

| Hours before departure | Previous leg departed by T | Previous leg arrived by T |
|---:|---:|---:|
| 12 | 503,813 (8.61%) | 207,093 (3.54%) |
| 6 | 1,407,447 (24.06%) | 951,046 (16.26%) |
| 3 | 3,762,625 (64.32%) | 1,175,043 (20.09%) |
| 1 | 5,494,016 (93.92%) | 3,803,032 (65.01%) |
| 0.5 | 5,528,860 (94.51%) | 5,003,531 (85.53%) |

### 4.7 Development-only G5 ablation results

At each checkpoint, the ablation used the four rolling-origin development folds from `make_splits` (January through April 2024) and seeds 0, 1, and 2. Within each fold–seed pair, both fits used the same training and validation rows, labels, LightGBM settings, and seed. The feature sets differed only by inclusion of the G5 columns. The holdout was unused. Flights and the raw schedule were filtered by scheduled departure and weather by observation time before feature building, with all three cut off at the end of development.

Each gain is the score with G5 minus the score without G5. The table reports mean ± sample standard deviation across 12 paired differences per checkpoint.

| Hours before departure | Paired ROC-AUC gain | Paired PR-AUC gain |
|---:|---:|---:|
| 12 | +0.045777 ± 0.003167 | +0.119245 ± 0.011733 |
| 6 | +0.055827 ± 0.003347 | +0.131692 ± 0.011361 |
| 3 | +0.094688 ± 0.004157 | +0.218440 ± 0.014686 |
| 1 | +0.120999 ± 0.004649 | +0.270941 ± 0.019068 |
| 0.5 | +0.133863 ± 0.004686 | +0.307811 ± 0.022109 |

Mean gains in both metrics increased at every shorter lead time. The mean ROC-AUC gain rose from 0.046 at 12 h to 0.134 at 0.5 h, while the mean PR-AUC gain rose from 0.119 to 0.308. Over the same interval the share of targets whose previous leg had departed by the checkpoint rose from 8.61% to 94.51% (Section 4.6).

BTS records the aircraft that actually flew. Same-day swaps can therefore affect the rotation links, and the data cannot separate their effect from the observed G5 gains. The size and direction of any swap bias remain unknown.
