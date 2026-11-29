"""G4 weather from the latest origin METAR available at each checkpoint."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flightdelay.features.leak import aligned_T, asof_col, is_utc


_WEATHER_FIELDS = {
    "temp_f": "g4_temp_f",
    "wind_kt": "g4_wind_kt",
    "gust_kt": "g4_gust_kt",
    "vis_mi": "g4_vis_mi",
    "ceiling_ft": "g4_ceiling_ft",
    "precip_in": "g4_precip_in",
    "wx_ts": "g4_ts",
    "wx_snow": "g4_snow",
    "wx_fog": "g4_fog",
    "wx_rain": "g4_rain",
}
G4_FEATURES = [*_WEATHER_FIELDS.values(), "g4_obs_age_min", "g4_wx_missing"]

_SOURCE = "IEM ASOS/METAR"
G4_AUDIT_ROWS = [
    (feature, f"{_SOURCE}: {source}", "observed-by-T",
     "Measurement from the latest origin observation at or before the checkpoint and within the age limit.")
    for source, feature in _WEATHER_FIELDS.items()
] + [
    ("g4_obs_age_min", f"{_SOURCE}: obs_utc", "observed-by-T",
     "Minutes from the selected observation to the checkpoint."),
    ("g4_wx_missing", f"{_SOURCE}: obs_utc", "observed-by-T",
     "Whether no observation at the origin is available within the checkpoint's lookback window."),
]


def build_g4_weather(
    targets: pd.DataFrame, weather: pd.DataFrame, T: pd.Series, max_age_h: float = 3
) -> pd.DataFrame:
    """Match weather backward by origin and retain the input row order and index.

    The tolerance includes an observation exactly at the age limit. If two reports have
    the same station and timestamp, prefer the report with more nonmissing G4
    measurements. If those counts tie, the last report in source order wins.
    """
    if not np.isfinite(max_age_h) or max_age_h < 0:
        raise ValueError("max_age_h must be a finite, nonnegative number")
    checkpoint = aligned_T(T, targets.index).astype("datetime64[ns, UTC]")
    observations = weather["obs_utc"]
    if not is_utc(observations):
        raise ValueError(f"obs_utc must be tz-aware UTC timestamps, got {observations.dtype}")
    observations = observations.astype("datetime64[ns, UTC]")

    # Join only on times and station IDs so the large target-side merge stays narrow.
    # Positional keys preserve alignment even if the target index contains duplicate labels.
    lookups = pd.DataFrame({
        "origin": targets["origin"].astype("string").array,
        "checkpoint": checkpoint.array,
        "target_pos": np.arange(len(targets)),
    }).dropna(subset=["origin"]).sort_values("checkpoint", kind="stable")
    measurements = weather[list(_WEATHER_FIELDS)].reset_index(drop=True)
    reports = pd.DataFrame({
        "origin": weather["iata"].astype("string").array,
        "obs_utc": observations.array,
        "report_pos": np.arange(len(weather)),
        "reported_fields": measurements.notna().sum(axis=1).to_numpy(dtype="int8"),
    }).dropna(subset=["origin", "obs_utc"])
    # Backward as-of picks the last row at a timestamp, so order ties by completeness.
    reports = reports.sort_values(["obs_utc", "reported_fields", "report_pos"]).drop(
        columns="reported_fields"
    )
    matches = pd.merge_asof(
        lookups, reports, by="origin", left_on="checkpoint", right_on="obs_utc",
        direction="backward", tolerance=pd.Timedelta(hours=max_age_h),
    )
    selected = np.full(len(targets), -1, dtype=np.intp)
    selected[matches["target_pos"].to_numpy()] = matches["report_pos"].fillna(-1).to_numpy(dtype=np.intp)

    stamp = observations.array.take(selected, allow_fill=True)
    missing = pd.isna(stamp)
    readings = measurements.reindex(selected)
    features = {
        feature: readings[source].to_numpy(dtype="float32", na_value=np.nan)
        for source, feature in _WEATHER_FIELDS.items()
    }
    features["g4_obs_age_min"] = (
        (checkpoint.array - stamp).total_seconds().astype("float32") / np.float32(60)
    )
    features["g4_wx_missing"] = missing.astype("int8")
    stamps = {asof_col(feature): stamp for feature in G4_FEATURES[:-1]}
    # With no recent report, the absence is only known at the checkpoint.
    stamps[asof_col("g4_wx_missing")] = pd.Series(stamp).where(
        ~missing, pd.Series(checkpoint.array)
    ).array
    return pd.DataFrame({**features, **stamps}, index=targets.index, copy=False)
