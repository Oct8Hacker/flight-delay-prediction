"""G5 rotation: the aircraft's earlier legs, exactly as far as they are known at T.

Why it matters: a late inbound aircraft is the single biggest cause of departure delay, and
also the easiest way to leak. The previous leg's delay is in the same table, one row up, but
at T it may not have happened yet. The rules that keep this leak-safe:

- **Which leg is "previous"** comes from the *schedule*: the same tail's latest scheduled
  departure strictly before the target's, at most ``rotation_max_gap_h`` (18 h) between the
  previous scheduled arrival and the target's scheduled departure. The schedule is known in
  advance. Ties on ``sched_dep_utc`` break on ``sched_arr_utc``, then ``flight_num``, and a
  leg tied with the target is never its previous leg.
- **What happened to it** is read only through actual times <= T. Departure delay appears
  only if it left by T, and arrival delay only if it landed by T. If it has not left, all we
  know is a lower bound: it is already ``T - sched_dep`` late.
- **Only timestamps are read.** A leg has departed by T if its ``actual_dep_utc`` <= T and
  arrived if its ``actual_arr_utc`` <= T. Delays are those times minus the scheduled ones.
  The ``cancelled`` and ``diverted`` flags have no timestamp and are never read. In the raw
  schedule a cancelled leg keeps the departure BTS recorded for it (pushback before the
  cancellation), and a diverted leg has an arrival only if it reached its scheduled
  destination (BTS ``DivArrDelay``). Both are real events with real times.
- **Cancelled legs stay in the chain.** If they were dropped, the "previous" leg would
  silently become the one before, a choice that uses the cancellation. So the chain is the
  raw ``schedule`` written by the cleaning stage, which keeps cancelled and diverted legs.
  Limitation: a cancelled leg with no tail cannot be placed in any aircraft's chain (25,678
  schedule rows over the study window, all of them cancelled), so for the next flight of that
  aircraft the previous leg is still the one before.
- **Missing tails** link to nothing: every feature is NaN and ``g5_has_prev_leg = 0``. A
  wrong aircraft's leg is worse than no leg. Tails are normalised by the cleaner
  (``clean.normalize_tail_numbers`` restores the N of Allegiant tails like ``323NV`` and
  blanks only empty values), so this module applies no format rule of its own. It still
  treats empty or blank strings as missing, because a blank tail would otherwise join every
  blank-tail flight into one fake aircraft.
- **"Today"** is the target's origin-local date of scheduled departure, not ``fl_date``,
  because BTS files a "2400" departure under the previous day.

Every feature carries an ``asof__`` stamp for ``flightdelay.features.leak``. Values that use
only the schedule are stamped ``KNOWN_IN_ADVANCE``, and values that use the fact that
something had *not* happened yet are stamped T.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from flightdelay.features.leak import KNOWN_IN_ADVANCE, _aligned_T, asof_col

G5_FEATURES = [
    "g5_has_prev_leg",          # a previous leg exists within the gap (schedule)
    "g5_sched_turn_min",        # target sched dep - prev sched arr (schedule)
    "g5_prev_same_station",     # prev lands where the target leaves from (schedule)
    "g5_prev_departed_by_T",
    "g5_prev_dep_delay",        # NaN unless departed by T
    "g5_prev_min_delay_by_T",   # dep delay if departed, else max(0, T - prev sched dep)
    "g5_prev_arrived_by_T",
    "g5_prev_arr_delay",        # NaN unless arrived by T
    "g5_inbound_slack_min",     # target sched dep - earliest inbound arrival known at T
    "g5_known_late_inbound",    # slack < 0: known at T that the aircraft can't be in on time
    "g5_prev2_dep_delay",       # leg before the previous one, if departed by T
    "g5_legs_sched_before",     # tail's legs scheduled earlier on the target's local day
    "g5_legs_flown_by_T",       # of those, how many had actually departed by T
]

_CHAIN_COLUMNS = ["tail", "origin", "dest", "flight_num", "sched_dep_utc", "sched_arr_utc",
                  "actual_dep_utc", "actual_arr_utc"]


def _valid_tail(tail: pd.Series) -> pd.Series:
    """The cleaned tail, with empty or blank strings also treated as missing (see module doc)."""
    tail = tail.astype("string")
    return tail.where(tail.str.strip().str.len().gt(0).fillna(False).astype(bool))


def _local_day_start(targets: pd.DataFrame, tz: Mapping[str, str]) -> pd.Series:
    """UTC instant of local midnight, at the origin, on the day of scheduled departure."""
    zones = targets["origin"].map(tz)
    if zones.isna().any():
        missing = sorted(targets.loc[zones.isna(), "origin"].astype(str).unique())
        raise ValueError(f"no time zone for origins {missing}")
    start = pd.Series(pd.NaT, index=targets.index, dtype=targets["sched_dep_utc"].dtype)
    for zone, idx in targets.groupby(zones, sort=False).groups.items():
        local = targets.loc[idx, "sched_dep_utc"].dt.tz_convert(zone).dt.normalize()
        start.loc[idx] = local.dt.tz_convert("UTC")
    return start


def _asof_lookup(left, right, left_on, direction, allow_exact):
    """Chain position of the same tail's leg next to ``left_on`` (NaN if none)."""
    q = left.dropna(subset=["tail"]).sort_values(left_on, kind="stable")
    if q.empty:
        return pd.Series(np.nan, index=left.index)
    m = pd.merge_asof(q[["row", "tail", left_on]], right, left_on=left_on, right_on="sched_dep_utc",
                      by="tail", direction=direction, allow_exact_matches=allow_exact)
    return pd.Series(m["pos"].to_numpy(dtype="float64"), index=m["row"].to_numpy()).reindex(left.index)


def build_g5_rotation(
    targets: pd.DataFrame,
    flights: pd.DataFrame | None,
    T: pd.Series,
    *,
    tz: Mapping[str, str],
    schedule: pd.DataFrame | None = None,
    max_gap_h: float | None = None,
) -> pd.DataFrame:
    """G5 features for ``targets`` at checkpoints ``T``, aligned to ``targets.index``.

    ``tz`` maps origin IATA -> IANA zone. ``schedule`` is the raw schedule from
    ``clean.clean_bts_with_schedule`` and is the chain. ``schedule=None`` chains on the
    cleaned flights and skips cancelled legs; tests only. It fails the leak check by design:
    whether a cleaned row exists after T is not known at T, and the corruption check varies
    those rows. The production build always passes the raw schedule and fails without it.
    ``max_gap_h`` defaults to ``rotation_max_gap_h``.
    """
    if max_gap_h is None:
        from flightdelay.config import load_config

        max_gap_h = load_config().rotation_max_gap_h
    T = _aligned_T(T, targets.index)
    source = schedule if schedule is not None else flights
    if source is None:
        raise ValueError("need flights or a schedule to find previous legs")

    chain = source[_CHAIN_COLUMNS].copy()
    chain["tail"] = _valid_tail(chain["tail"])
    # Delays come from the timestamps, so a leg's delay exists exactly when its event time does.
    # The raw schedule has no delay columns, and a delay column is never read.
    chain["dep_delay_min"] = (chain["actual_dep_utc"] - chain["sched_dep_utc"]).dt.total_seconds() / 60
    chain["arr_delay_min"] = (chain["actual_arr_utc"] - chain["sched_arr_utc"]).dt.total_seconds() / 60
    chain = (chain.dropna(subset=["tail", "sched_dep_utc"])
             .sort_values(["tail", "sched_dep_utc", "sched_arr_utc", "flight_num"], kind="stable")
             .reset_index(drop=True))
    chain["pos"] = np.arange(len(chain), dtype="int64")
    chain["tail_start"] = chain.groupby("tail")["pos"].transform("min")
    # merge_asof needs the right side sorted on its key. A stable sort keeps tied legs in
    # chain order, so "the last match" is the leg that sorts last in the chain.
    right = chain[["sched_dep_utc", "tail", "pos"]].sort_values("sched_dep_utc", kind="stable")

    n = len(targets)
    rows = pd.RangeIndex(n)
    tsched = targets["sched_dep_utc"].reset_index(drop=True)
    Tr = T.reset_index(drop=True)
    tail = _valid_tail(targets["tail"]).reset_index(drop=True)
    tail_ok = tail.notna()
    q = pd.DataFrame({"row": rows, "tail": tail, "sched_dep_utc": tsched,
                      "day_start": _local_day_start(targets, tz).reset_index(drop=True)})

    before = _asof_lookup(q, right, "sched_dep_utc", "backward", allow_exact=False)
    first_today = _asof_lookup(q, right, "day_start", "forward", allow_exact=True)

    def at(col, pos):
        return chain[col].reindex(pos.fillna(-1).astype("int64").to_numpy()).reset_index(drop=True)

    def mins(td):
        return td.dt.total_seconds() / 60

    # ---- previous leg (schedule), then what was observable about it at T
    p_sd, p_sa = at("sched_dep_utc", before), at("sched_arr_utc", before)
    has = before.notna() & ((tsched - p_sa) <= pd.Timedelta(hours=max_gap_h))
    prev = before.where(has)
    p_sd, p_sa = at("sched_dep_utc", prev), at("sched_arr_utc", prev)
    p_ad, p_aa = at("actual_dep_utc", prev), at("actual_arr_utc", prev)
    dep = (p_ad <= Tr).fillna(False).astype(bool)
    arr = (p_aa <= Tr).fillna(False).astype(bool)

    block = p_sa - p_sd
    # Earliest arrival consistent with what is known at T. The duration is always the
    # *scheduled* block (CRSElapsedTime). The actual arrival is used only once it is <= T.
    not_left_eta = p_sd.where(p_sd > Tr, Tr) + block
    eta = not_left_eta.mask(dep, p_ad + block).mask(arr, p_aa)
    slack = mins(tsched - eta).where(has)

    # ---- the leg before that, if it chains within the gap too
    p2 = (prev - 1).where(prev - 1 >= at("tail_start", prev))
    p2 = p2.where((p_sd - at("sched_arr_utc", p2)) <= pd.Timedelta(hours=max_gap_h))
    p2_ad = at("actual_dep_utc", p2)
    dep2 = (p2_ad <= Tr).fillna(False).astype(bool)

    # ---- legs earlier on the target's local day: chain positions [first_today, before]
    lo = first_today
    count = (before - lo + 1).clip(lower=0).fillna(0).where(tail_ok)
    act = chain["actual_dep_utc"]
    flown = np.zeros(n)
    k_max = int(count.max()) if count.notna().any() else 0
    lo_arr = lo.fillna(0).to_numpy(dtype="int64")
    cnt = count.fillna(0).to_numpy(dtype="int64")
    T_ns = Tr.to_numpy(dtype="datetime64[ns]")
    act_ns = act.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    for k in range(k_max):
        use = k < cnt
        idx = lo_arr[use] + k
        flown[use] += act_ns[idx] <= T_ns[use]  # NaT compares False: not flown
    flown = pd.Series(flown).where(tail_ok)

    f = pd.DataFrame(index=rows)
    f["g5_has_prev_leg"] = has.astype("int8")
    f["g5_sched_turn_min"] = mins(tsched - p_sa).where(has)
    f["g5_prev_same_station"] = (at("dest", prev) == targets["origin"].reset_index(drop=True)) \
        .astype("float").where(has)
    f["g5_prev_departed_by_T"] = dep.astype("float").where(has)
    f["g5_prev_dep_delay"] = at("dep_delay_min", prev).astype("float").where(dep & has)
    overdue = mins(Tr - p_sd).clip(lower=0)
    f["g5_prev_min_delay_by_T"] = at("dep_delay_min", prev).astype("float").where(dep, overdue).where(has)
    f["g5_prev_arrived_by_T"] = arr.astype("float").where(has)
    f["g5_prev_arr_delay"] = at("arr_delay_min", prev).astype("float").where(arr & has)
    f["g5_inbound_slack_min"] = slack
    f["g5_known_late_inbound"] = (slack < 0).astype("float").where(has)
    f["g5_prev2_dep_delay"] = at("dep_delay_min", p2).astype("float").where(dep2)
    f["g5_legs_sched_before"] = count
    f["g5_legs_flown_by_T"] = flown
    for c in G5_FEATURES[1:]:
        f[c] = f[c].astype("float32")

    utc = "datetime64[ns, UTC]"
    known = pd.Series(KNOWN_IN_ADVANCE, index=rows, dtype=utc)
    Tu = Tr.astype(utc)
    p_ad_u, p_aa_u = p_ad.astype(utc), p_aa.astype(utc)
    stamps = {
        "g5_has_prev_leg": known,
        "g5_sched_turn_min": known.where(has),
        "g5_prev_same_station": known.where(has),
        "g5_prev_departed_by_T": p_ad_u.where(dep, Tu).where(has),     # "not yet" is known at T
        "g5_prev_dep_delay": p_ad_u.where(dep & has),
        "g5_prev_min_delay_by_T": p_ad_u.where(dep, Tu).where(has),
        "g5_prev_arrived_by_T": p_aa_u.where(arr, Tu).where(has),
        "g5_prev_arr_delay": p_aa_u.where(arr & has),
        "g5_inbound_slack_min": Tu.mask(dep, p_ad_u).mask(arr, p_aa_u).where(has),
        "g5_known_late_inbound": Tu.mask(dep, p_ad_u).mask(arr, p_aa_u).where(has),
        "g5_prev2_dep_delay": p2_ad.astype(utc).where(dep2),
        "g5_legs_sched_before": known.where(tail_ok),
        "g5_legs_flown_by_T": Tu.where(tail_ok),
    }
    for c in G5_FEATURES:
        f[asof_col(c)] = stamps[c]
    f.index = targets.index
    return f


_SCHED = "BTS schedule: same tail's legs"
_OBS = "BTS actual times of the same tail's earlier legs"
G5_AUDIT_ROWS = [
    ("g5_has_prev_leg", _SCHED, "known-in-advance",
     "Previous leg = same tail's latest scheduled departure before this one, within 18 h."),
    ("g5_sched_turn_min", _SCHED, "known-in-advance", "Scheduled turnaround: both times are from the schedule."),
    ("g5_prev_same_station", _SCHED, "known-in-advance",
     "Whether the previous leg lands at this flight's origin. 0 means a leg is missing between them."),
    ("g5_prev_departed_by_T", _OBS, "observed-by-T",
     "Previous leg's actual departure <= T, also for a leg cancelled after pushback."),
    ("g5_prev_dep_delay", _OBS, "observed-by-T", "Shown only if the previous leg departed by T."),
    ("g5_prev_min_delay_by_T", _OBS, "observed-by-T",
     "Its delay if departed by T, else the lower bound max(0, T - scheduled departure)."),
    ("g5_prev_arrived_by_T", _OBS, "observed-by-T", "Previous leg's actual arrival <= T. A diverted leg arrives only if it reached its "
     "scheduled destination (BTS DivArrDelay)."),
    ("g5_prev_arr_delay", _OBS, "observed-by-T", "Shown only if the previous leg arrived by T."),
    ("g5_inbound_slack_min", _OBS, "observed-by-T",
     "Scheduled departure minus the earliest inbound arrival consistent with what is known at T."),
    ("g5_known_late_inbound", _OBS, "observed-by-T",
     "Slack < 0: by T it is certain the aircraft cannot be in by scheduled departure."),
    ("g5_prev2_dep_delay", _OBS, "observed-by-T", "Leg before the previous one, shown only if it departed by T."),
    ("g5_legs_sched_before", _SCHED, "known-in-advance",
     "Same tail's legs scheduled earlier on this flight's origin-local day (not fl_date: 2400 rule)."),
    ("g5_legs_flown_by_T", _OBS, "observed-by-T", "Of those legs, how many had actually departed by T."),
]
