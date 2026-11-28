"""Stand-in weather builder for dataset build tests until PR #18 merges."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd

from flightdelay.features.leak import asof_col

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

def install_g4_stub(monkeypatch, *, builder=build_g4_weather, audit_rows=G4_AUDIT_ROWS):
    """Register the weather stub under its production module name for one test."""
    mod = types.ModuleType("flightdelay.features.weather")
    mod.build_g4_weather = builder
    mod.G4_AUDIT_ROWS = audit_rows
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
