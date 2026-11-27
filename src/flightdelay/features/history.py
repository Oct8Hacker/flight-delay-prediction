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
