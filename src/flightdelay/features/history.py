"""Historical delay rates use completed UTC days so no checkpoint sees a later departure."""

import pandas as pd


def _window_counts(history, queries, keys, days):
    """Count departures in [day - days, day) using differences of cumulative totals."""
    daily = (history.groupby([*keys, "day"], observed=True)["late"]
             .agg(late="sum", total="count").reset_index().sort_values("day"))
    columns = ["late", "total"]
    if keys:
        daily[columns] = daily.groupby(keys, observed=True)[columns].cumsum()
    else:
        daily[columns] = daily[columns].cumsum()

    # Many flights share each lookup. Evaluate both boundaries once per distinct key/day.
    distinct = queries[[*keys, "day"]].drop_duplicates().sort_values("day").reset_index(drop=True)

    def before(offset):
        at = distinct.assign(day=distinct["day"] - pd.Timedelta(days=offset))
        return pd.merge_asof(at, daily, on="day", by=keys or None,
                             allow_exact_matches=False)[columns].fillna(0)

    totals = distinct.join(before(0) - before(days))
    return queries.merge(totals, on=[*keys, "day"], how="left", validate="many_to_one")[columns]

def build_g2_history(targets, flights, T):
    """Smooth each group's rate towards the observable network rate in the same window.

    A previously unseen group inherits the network rate. An empty network window
    yields NaN because no historical estimate is available.
    """
    from flightdelay.config import load_config

    cfg = load_config()
    keys = ["carrier", "origin", "dest"]
    history = flights[keys + ["late"]].assign(day=flights.actual_dep_utc.dt.tz_convert("UTC").dt.floor("D"))
    queries = targets[keys].assign(day=T.reindex(targets.index).dt.tz_convert("UTC").dt.floor("D"))
    history["hour"] = flights.sched_dep_utc.dt.tz_convert("UTC").dt.hour
    queries["hour"] = targets.sched_dep_utc.dt.tz_convert("UTC").dt.hour
    network = _window_counts(history, queries, [], cfg.history_window_days)
    prior = network.late / network.total.where(network.total > 0)
    groups = {"carrier": ["carrier"], "origin": ["origin"], "route": ["origin", "dest"]}
    groups["carrier_origin_hour"] = ["carrier", "origin", "hour"]
    result = pd.DataFrame(index=targets.index)
    for name, group in groups.items():
        counts = _window_counts(history, queries, group, cfg.history_window_days)
        rate = (counts.late + cfg.history_prior_m * prior) / (counts.total + cfg.history_prior_m)
        result["g2_rate_" + name] = rate.to_numpy()
    return result

# Rows for the combined AuditRow(column, source, audit_type, justification) table.
G2_AUDIT_ROWS = [
    ("g2_rate_" + group, "BTS cleaned departures: " + source, "observed-by-T",
     "Only actual departures in the 90 completed UTC days before the checkpoint "
     "supply late labels for the group and its network prior.")
    for group, source in [
        ("carrier", "carrier"), ("origin", "origin"), ("route", "origin, dest"),
        ("carrier_origin_hour", "carrier, origin, scheduled UTC departure hour"),
    ]
]
