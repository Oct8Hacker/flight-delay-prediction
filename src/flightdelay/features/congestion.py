"""Airport activity from scheduled legs and events observable by each checkpoint."""

import numpy as np
import pandas as pd


G3_AUDIT_ROWS = [
    (
        "g3_deps_last3h", "BTS raw schedule: origin and actual departure",
        "observed-by-T", "Count other departures from the target origin in (T - window, T].",
    ),
    (
        "g3_mean_delay_last3h", "BTS raw schedule: scheduled and actual departure",
        "observed-by-T", "Average the signed delays of those observed departures.",
    ),
    (
        "g3_late_share_last3h", "BTS raw schedule: scheduled and actual departure",
        "observed-by-T", "Share of those observed departures delayed by at least the late threshold.",
    ),
    (
        "g3_dest_arr_late_share_last3h", "BTS raw schedule: destination and gate times",
        "observed-by-T", "Share of other arrivals at the target origin in (T - window, T] "
        "delayed by at least the late threshold. Scheduled and actual departures must "
        "each be at or before their respective arrivals.",
    ),
    (
        "g3_overdue_now", "BTS raw schedule: origin and departure times",
        "observed-by-T", "Count other flights at the target origin scheduled in [T - window, T) "
        "with no observed departure by T. The final cancellation flag is not used.",
    ),
]


def _window_sum(values, start, end, own_position, own_in_window):
    cumulative = np.concatenate(([0], np.cumsum(values)))
    total = cumulative[end] - cumulative[start]
    total[own_in_window] -= values[own_position[own_in_window]]
    return total


def _recent_events(targets, schedule, starts, ends, event, late_threshold_min):
    airport_column = "origin" if event == "dep" else "dest"
    scheduled_column = f"sched_{event}_utc"
    actual_column = f"actual_{event}_utc"
    columns = ["flight_id", airport_column, scheduled_column, actual_column]
    if event == "arr":
        # An arrival is usable only if the departure had already been observed.
        valid_schedule = schedule["sched_dep_utc"].le(schedule[scheduled_column])
        departed_by_arrival = schedule["actual_dep_utc"].le(schedule[actual_column])
        observed = schedule.loc[valid_schedule & departed_by_arrival, columns]
    else:
        observed = schedule[columns].dropna(subset=[scheduled_column, actual_column])
    by_airport = observed.groupby(airport_column, observed=True)
    target_ids = targets["flight_id"].to_numpy()
    totals = {"count": np.zeros(len(targets), dtype=np.int64),
              "late": np.zeros(len(targets), dtype=np.int64)}
    if event == "dep":
        totals["delay"] = np.zeros(len(targets))

    for airport, positions in targets.groupby("origin", observed=True).indices.items():
        if airport not in by_airport.indices:
            continue
        events = by_airport.get_group(airport).sort_values(actual_column)
        actual = events[actual_column].to_numpy(dtype="datetime64[ns]")
        scheduled = events[scheduled_column].to_numpy(dtype="datetime64[ns]")
        delay = (actual - scheduled) / np.timedelta64(1, "m")
        # Inserting to the right at both ends gives (T - window, T].
        start = np.searchsorted(actual, starts[positions], side="right")
        end = np.searchsorted(actual, ends[positions], side="right")

        # The schedule includes target flights too. Their own outcomes are never predictors.
        own_position = pd.Index(events["flight_id"]).get_indexer(target_ids[positions])
        own_in_window = (start <= own_position) & (own_position < end)
        totals["count"][positions] = end - start - own_in_window
        totals["late"][positions] = _window_sum(
            delay >= late_threshold_min, start, end, own_position, own_in_window,
        )
        if event == "dep":
            totals["delay"][positions] = _window_sum(
                delay, start, end, own_position, own_in_window,
            )

    return pd.DataFrame(totals, index=targets.index)


def _overdue_counts(targets, schedule, starts, ends, window):
    """Count the intervals in which other scheduled flights are overdue."""
    columns = ["flight_id", "origin", "sched_dep_utc", "actual_dep_utc"]
    scheduled_flights = schedule[columns].dropna(subset=["sched_dep_utc"])
    by_airport = scheduled_flights.groupby("origin", observed=True)
    target_ids = targets["flight_id"].to_numpy()
    counts = np.zeros(len(targets), dtype=np.int64)

    for airport, positions in targets.groupby("origin", observed=True).indices.items():
        if airport not in by_airport.indices:
            continue
        events = by_airport.get_group(airport)
        scheduled = events["sched_dep_utc"].to_numpy(dtype="datetime64[ns]")
        actual = events["actual_dep_utc"].to_numpy(dtype="datetime64[ns]")
        can_be_overdue = np.isnat(actual) | (actual > scheduled)
        scheduled = scheduled[can_be_overdue]
        actual = actual[can_be_overdue]
        expires = scheduled + window
        departs_before_expiry = actual <= expires
        cutoffs = ends[positions]

        # A flight becomes overdue strictly after its scheduled time. It stops
        # at actual departure, or after its scheduled time leaves the window.
        started = np.searchsorted(np.sort(scheduled), cutoffs, side="left")
        departed = np.searchsorted(np.sort(actual[departs_before_expiry]), cutoffs, side="right")
        expired = np.searchsorted(np.sort(expires[~departs_before_expiry]), cutoffs, side="left")
        counts[positions] = started - departed - expired

        event_ids = events["flight_id"].to_numpy()[can_be_overdue]
        own = pd.Index(event_ids).get_indexer(target_ids[positions])
        matched = own >= 0
        own_scheduled = scheduled[own[matched]]
        own_actual = actual[own[matched]]
        own_cutoff = cutoffs[matched]
        own_overdue = ((own_scheduled >= starts[positions[matched]]) & (own_scheduled < own_cutoff)
                       & (np.isnat(own_actual) | (own_actual > own_cutoff)))
        counts[positions[matched]] -= own_overdue

    return counts


def build_g3_congestion(
    targets: pd.DataFrame,
    flights: pd.DataFrame,
    T: pd.Series,
    window_h: float = 3,
    *,
    late_threshold_min: int = 15,
) -> pd.DataFrame:
    """Summarize recent events and overdue flights at each target origin.

    The raw schedule supplies stable flight IDs and UTC event times. A recorded
    departure or arrival can count even if the leg later cancelled or diverted.
    Arrival records need a valid scheduled and actual event order.
    Observed events use (T - window, T]. Overdue flights use scheduled times in
    [T - window, T) and count until an actual departure is observed. Delay
    summaries are missing when there are no eligible events.
    """
    checkpoint = T.reindex(targets.index).astype("datetime64[ns, UTC]")
    ends = checkpoint.to_numpy(dtype="datetime64[ns]")
    window = pd.Timedelta(hours=window_h).to_timedelta64()
    starts = ends - window
    dep = _recent_events(targets, flights, starts, ends, "dep", late_threshold_min)
    arr = _recent_events(targets, flights, starts, ends, "arr", late_threshold_min)
    observed_departures = dep["count"].where(dep["count"] > 0)
    observed_arrivals = arr["count"].where(arr["count"] > 0)
    features = pd.DataFrame({
        "g3_deps_last3h": dep["count"],
        "g3_mean_delay_last3h": dep["delay"] / observed_departures,
        "g3_late_share_last3h": dep["late"] / observed_departures,
        "g3_dest_arr_late_share_last3h": arr["late"] / observed_arrivals,
        "g3_overdue_now": _overdue_counts(targets, flights, starts, ends, window),
    })
    # The full window, including the absence of any other events, is known at T.
    for column in features.columns:
        features[f"asof__{column}"] = checkpoint
    return features
