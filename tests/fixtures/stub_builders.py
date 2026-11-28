"""Stand-in G3 and G4 builders for testing the dataset build until the real ones merge
(G3 congestion: PR #19, G4 weather: PR #18). G1, G2 and G5 are the real builders.

Each stub has the plan's signature, returns ``gX_`` columns aligned to ``targets.index`` with
``asof__`` stamps, and defines ``GX_AUDIT_ROWS``, so it exercises the same contract as the
real builder. They are deliberately tiny but leak-safe, because the end-to-end leak test runs
on them. ``install_stubs`` registers them under the real module names (tests only). The
production build never falls back to them.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd

from flightdelay.features.leak import asof_col

STUB_MODULES = {
    "G3": "flightdelay.features.congestion",
    "G4": "flightdelay.features.weather",
}


def _ns(s: pd.Series) -> np.ndarray:
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def build_g3_congestion(targets, flights, T, window_h=3):
    """Departures at the origin with actual_dep in (T - window, T]."""
    count = np.zeros(len(targets))
    Tn = _ns(T)
    origin = targets["origin"].to_numpy()
    for ap, grp in flights.dropna(subset=["actual_dep_utc"]).groupby("origin"):
        dep = np.sort(_ns(grp["actual_dep_utc"]))
        m = origin == ap
        hi = np.searchsorted(dep, Tn[m], side="right")
        lo = np.searchsorted(dep, Tn[m] - np.timedelta64(int(window_h * 3600), "s"), side="right")
        count[m] = hi - lo
    out = pd.DataFrame({"g3_deps_last3h": count.astype("float32")}, index=targets.index)
    out[asof_col("g3_deps_last3h")] = T.astype("datetime64[ns, UTC]")  # a count as of T
    return out


G3_AUDIT_ROWS = [("g3_deps_last3h", "stub: origin departures", "observed-by-T", "stub")]


def build_g4_weather(targets, weather, T, max_age_h=3):
    """Latest observation at the origin with obs_utc <= T, missing if older than max_age_h."""
    q = pd.DataFrame({"row": np.arange(len(targets)), "origin": targets["origin"].to_numpy(),
                      "T": T.astype("datetime64[ns, UTC]").to_numpy()}).sort_values("T")
    w = weather[["iata", "obs_utc", "wind_kt"]].sort_values("obs_utc")
    w = w.assign(obs_utc=w["obs_utc"].astype("datetime64[ns, UTC]"), iata=w["iata"].astype(object))
    q["origin"] = q["origin"].astype(object)
    m = pd.merge_asof(q, w, left_on="T", right_on="obs_utc", left_by="origin", right_by="iata",
                      direction="backward").sort_values("row")
    fresh = (m["T"] - m["obs_utc"]) <= pd.Timedelta(hours=max_age_h)
    out = pd.DataFrame(index=targets.index)
    out["g4_wind_kt"] = m["wind_kt"].where(fresh).to_numpy(dtype="float32")
    out["g4_wx_missing"] = (~fresh).to_numpy().astype("float32")
    obs = m["obs_utc"].where(fresh).to_numpy()
    out[asof_col("g4_wind_kt")] = pd.Series(obs, index=targets.index, dtype="datetime64[ns, UTC]")
    # "no fresh observation" is a fact known at T
    out[asof_col("g4_wx_missing")] = out[asof_col("g4_wind_kt")].fillna(T.astype("datetime64[ns, UTC]"))
    return out


G4_AUDIT_ROWS = [("g4_wind_kt", "stub: METAR", "observed-by-T", "stub"),
                 ("g4_wx_missing", "stub: METAR", "observed-by-T", "stub")]

_STUBS = {
    "G3": (build_g3_congestion, G3_AUDIT_ROWS),
    "G4": (build_g4_weather, G4_AUDIT_ROWS),
}


def install_stubs(monkeypatch, groups=("G3", "G4"), **overrides):
    """Register stub modules under the real builder module names for one test.

    ``overrides`` replaces a group's builder or audit rows, e.g. ``G3=(fn, rows)``.
    """
    for g in groups:
        fn, rows = overrides.get(g, _STUBS[g])
        mod = types.ModuleType(STUB_MODULES[g])
        setattr(mod, _STUBS[g][0].__name__, fn)  # always under the real function name
        setattr(mod, f"{g}_AUDIT_ROWS", rows)
        monkeypatch.setitem(sys.modules, STUB_MODULES[g], mod)
