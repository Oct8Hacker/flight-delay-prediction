"""Streamlit dashboard for the saved flight-delay predictions and analyses."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from flightdelay.config import Config, load_config
from flightdelay.dashboard import flight_catalog, flight_context, flight_predictions, prediction_files
from flightdelay.features.build import features_path

MODEL_LABELS = {
    "majority": "Majority baseline", "hist_rate": "Historical-rate baseline",
    "decision_tree": "Decision tree", "random_forest": "Random forest",
    "logreg": "Logistic regression", "pca_logreg": "PCA + logistic regression",
    "adaboost": "AdaBoost", "sklearn_gb": "Gradient boosting", "xgboost": "XGBoost",
    "lightgbm": "LightGBM", "catboost": "CatBoost",
}
COLORS = ["#007a7b", "#3155a4", "#ba592a", "#8062a3", "#456b38", "#a54867",
          "#8c6722", "#35647f", "#9e403a", "#598144", "#656fa8"]
GROUP_LABELS = {"G1": "Schedule", "G2": "History", "G3": "Congestion", "G4": "Weather", "G5": "Rotation"}


@st.cache_data(show_spinner=False)
def cached_catalog(path, version):
    return flight_catalog(path)


@st.cache_data(show_spinner=False)
def cached_prediction(path, version, flight_id):
    return flight_predictions(path, flight_id)


@st.cache_data(show_spinner=False)
def cached_context(path, version, flight_ids):
    return flight_context(path, flight_ids)


def checkpoint_context(cfg: Config, checkpoint, flight_ids):
    path = features_path(cfg, checkpoint)
    if not path.is_file():
        return pd.DataFrame()
    return cached_context(path, path.stat().st_mtime_ns, flight_ids)


def flight_label(row):
    route = row.origin
    if pd.notna(row.get("g1_dest")):
        route += f" → {row['g1_dest']}"
    carrier = row.get("g1_carrier")
    carrier_label = f" · {carrier}" if pd.notna(carrier) else ""
    return f"{row.sched_dep_utc:%H:%M} UTC · {route}{carrier_label} · ID {row.flight_id}"


def show_flight(cfg: Config, sources):
    if not sources:
        st.info("No saved predictions are available yet. Build a development preview after generating the 6h and 1h feature tables.")
        st.code("python scripts/build_ui_demo.py", language="bash")
        return

    source = st.selectbox("Prediction source", list(sources)) if len(sources) > 1 else next(iter(sources))
    files = sources[source]
    holdout = source == "Final holdout"
    st.caption("Past flights scored in the completed final holdout run." if holdout
               else "Past flights scored on the development validation fold.")

    catalog_checkpoint, catalog_path = next(iter(files.items()))
    catalog = cached_catalog(catalog_path, catalog_path.stat().st_mtime_ns)
    if catalog.empty:
        st.info("The selected source has no saved flights.")
        return
    airport_col, date_col = st.columns(2)
    airport = airport_col.selectbox("Departure airport", sorted(catalog["origin"].unique()))
    departures = catalog.loc[catalog["origin"] == airport]
    available_dates = departures["sched_dep_utc"].dt.date
    date = date_col.selectbox("Departure date (UTC)", sorted(available_dates.unique(), reverse=True),
                              format_func=lambda value: value.strftime("%d %b %Y"))
    flights = departures.loc[available_dates == date]
    if holdout:
        context = checkpoint_context(cfg, catalog_checkpoint, tuple(flights["flight_id"]))
        flights = flights.drop(columns=context.columns, errors="ignore").join(context, on="flight_id")
    labels = {row.flight_id: flight_label(row) for _, row in flights.iterrows()}
    flight_id = st.selectbox("Scheduled flight", list(labels), format_func=labels.__getitem__)
    checkpoint_col, model_col = st.columns(2)
    checkpoint = checkpoint_col.radio("Predict at", list(files), horizontal=True,
                                      format_func=lambda hours: f"{hours:g}h before departure")

    path = files[checkpoint]
    try:
        row, probabilities = cached_prediction(path, path.stat().st_mtime_ns, flight_id)
    except ValueError:
        st.warning("This flight has no unique saved prediction at the selected checkpoint.")
        return
    if not probabilities:
        st.warning("No model probabilities are available for this flight at the selected checkpoint.")
        return
    model = model_col.selectbox("Model", list(probabilities),
                                format_func=lambda value: MODEL_LABELS.get(value, value))
    probability = probabilities[model]
    cutoff = row.sched_dep_utc - pd.Timedelta(hours=checkpoint)
    overdue = row.get("g3_overdue_now")
    if holdout:
        context = checkpoint_context(cfg, checkpoint, (flight_id,))
        if flight_id in context.index and "g3_overdue_now" in context.columns:
            overdue = context.at[flight_id, "g3_overdue_now"]

    with st.container(border=True):
        forecast, context = st.columns([3, 2])
        forecast.metric(f"Chance of departing {cfg.late_threshold_min}+ minutes late", f"{probability:.1%}")
        forecast.progress(probability)
        forecast.caption(f"Prediction checkpoint · {cutoff:%d %b %Y, %H:%M} UTC")
        context.write(f"**Scheduled departure**  {row.sched_dep_utc:%H:%M} UTC")
        if pd.notna(overdue):
            context.write(f"**Overdue flights at {row.origin}**  {int(overdue)}")
        if pd.notna(row.get("late")):
            outcome = "Delayed" if row["late"] == 1 else "Below the delay threshold"
            context.write(f"**Observed outcome**  {outcome} ({row.dep_delay_min:+g} min)")


def model_filter(scores, key):
    scores = scores.assign(model_label=scores["model"].map(lambda value: MODEL_LABELS.get(value, value)))
    options = scores["model_label"].unique().tolist()
    chosen = st.multiselect("Models", options, default=options[:min(2, len(options))], key=key)
    return scores.loc[scores["model_label"].isin(chosen)]


def show_validation(path: Path, preview_path: Path, *, ladder: bool):
    if not path.is_file() and preview_path.is_file():
        path = preview_path
        st.caption("Development preview · Sampled flights and lightweight model settings")
    if not path.is_file():
        st.info("The development analysis figures will appear here after the validation reports are generated.")
        st.code("python scripts/run_analysis.py", language="bash")
        return
    scores = pd.read_csv(path)
    chart_type = "ladder" if ladder else "lead"
    if ladder:
        horizon = st.radio("Checkpoint", sorted(scores["checkpoint"].unique(), reverse=True), horizontal=True,
                           key="ladder_checkpoint", format_func=lambda value: f"{value:g}h")
        scores = scores.loc[scores["checkpoint"] == horizon]
        scores = scores.assign(group_name=scores["added_group"].map(GROUP_LABELS))
    metric = st.radio("Metric", ["PR-AUC", "ROC-AUC"], horizontal=True, key=f"{chart_type}_metric")
    selected = model_filter(scores, f"{chart_type}_models")
    if selected.empty:
        st.info("Select a model to display its validation scores.")
        return
    metric_name = metric.lower().replace("-", "_")
    axis = (alt.X("group_name:N", title="Feature group added (cumulative)", sort=list(GROUP_LABELS.values()),
                  axis=alt.Axis(labelAngle=0))
            if ladder else alt.X("checkpoint:Q", title="Hours before departure", scale=alt.Scale(reverse=True)))
    chart = alt.Chart(selected).mark_line(point=True, strokeWidth=2.5).encode(
        x=axis,
        y=alt.Y(f"{metric_name}_mean:Q", title=metric, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model_label:N", title="Model", scale=alt.Scale(range=COLORS)),
        tooltip=[
            alt.Tooltip("model_label:N", title="Model"),
            alt.Tooltip("group_name:N", title="Last group added") if ladder
            else alt.Tooltip("checkpoint:Q", title="Hours before departure"),
            alt.Tooltip(f"{metric_name}_mean:Q", title=f"Mean {metric}", format=".3f"),
            alt.Tooltip(f"{metric_name}_std:Q", title="Standard deviation", format=".3f"),
        ],
    ).properties(height=320)
    st.altair_chart(chart, width="stretch")


def show_calibration(cfg: Config, preview: Path, final: Path, holdout_available: bool):
    directory = final if holdout_available else preview
    source = "Final holdout" if holdout_available else "Development preview"
    files = {h: directory / f"calibration_T{h:g}h.csv" for h in cfg.checkpoint_hours}
    files = {h: path for h, path in files.items() if path.is_file()}
    if not files:
        st.info("Calibration appears after preview predictions or the final holdout reports are generated.")
        return
    st.caption(source)
    horizon = st.radio("Checkpoint", list(files), horizontal=True, key="calibration_checkpoint",
                       format_func=lambda value: f"{value:g}h")
    scores = model_filter(pd.read_csv(files[horizon]), "calibration_models")
    if scores.empty:
        st.info("Select a model to display its calibration curve.")
        return
    ideal = pd.DataFrame({"mean_prediction": [0.0, 1.0], "observed_rate": [0.0, 1.0]})
    axes = {
        "x": alt.X("mean_prediction:Q", title="Mean predicted probability", scale=alt.Scale(domain=[0, 1])),
        "y": alt.Y("observed_rate:Q", title="Observed fraction delayed", scale=alt.Scale(domain=[0, 1])),
    }
    diagonal = alt.Chart(ideal).mark_line(color="#8497a8", strokeDash=[5, 5]).encode(**axes)
    curves = alt.Chart(scores).mark_line(point=True, strokeWidth=2.5).encode(
        **axes, color=alt.Color("model_label:N", title="Model", scale=alt.Scale(range=COLORS)),
        tooltip=[
            alt.Tooltip("model_label:N", title="Model"),
            alt.Tooltip("mean_prediction:Q", title="Mean prediction", format=".1%"),
            alt.Tooltip("observed_rate:Q", title="Observed delay rate", format=".1%"),
            alt.Tooltip("count:Q", title="Flights"),
        ],
    )
    st.altair_chart((diagonal + curves).properties(height=320), width="stretch")
    st.caption("The dashed line shows perfect calibration. Lower Brier scores mean better probability estimates.")
    brier = scores[["model_label", "brier"]].drop_duplicates().sort_values("brier")
    st.dataframe(brier, hide_index=True, column_config={
        "model_label": "Model", "brier": st.column_config.NumberColumn("Brier score", format="%.4f"),
    })


def main():
    st.set_page_config(page_title="Flight delay dashboard", layout="centered")
    st.markdown("""
        <style>
        .stApp { background: #f3f7fa; }
        .block-container { max-width: 64rem; padding-top: 3.4rem; }
        div[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-radius: 1rem; }
        div[data-testid="stMetricValue"] { color: #067879; font-weight: 700; }
        </style>
        """, unsafe_allow_html=True)
    cfg = load_config()
    preview = cfg.paths["processed"] / "ui_demo"
    reports = cfg.paths["reports"]
    holdout = prediction_files(reports / "test", cfg.checkpoint_hours, holdout=True)
    development = prediction_files(preview, cfg.checkpoint_hours, holdout=False)
    sources = {label: files for label, files in (
        ("Development preview", development), ("Final holdout", holdout),
    ) if files}

    st.title("Flight delay dashboard")
    st.caption(f"Gate departure risk · Delay threshold {cfg.late_threshold_min} minutes")
    flights, analyses = st.tabs(["Explore a flight", "Compare analyses"])
    with flights:
        show_flight(cfg, sources)
    with analyses:
        choice = st.selectbox("Analysis", ["Feature ladder", "Lead-time comparison", "Calibration"])
        if choice == "Calibration":
            show_calibration(cfg, preview / "analysis", reports / "test", bool(holdout))
        else:
            filename = "ladder_summary.csv" if choice == "Feature ladder" else "time_curve_summary.csv"
            show_validation(reports / "analysis" / filename, preview / "analysis" / filename,
                            ladder=choice == "Feature ladder")


if __name__ == "__main__":
    main()
