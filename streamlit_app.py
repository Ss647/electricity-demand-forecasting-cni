from __future__ import annotations

import io
import json
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# Private dashboard data repository. The public app reads these files through
# the GitHub Contents API using a read-only token stored in Streamlit Secrets.
GITHUB_OWNER = "Ss647"
GITHUB_DATA_REPO = "electricity-demand-forecasting-cni-data"
GITHUB_BRANCH = "main"
GITHUB_API_BASE = (
    f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_DATA_REPO}/contents"
)
LOCAL_TZ = "Pacific/Auckland"

st.set_page_config(
    page_title="CNI Electricity Demand Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
      div[data-testid="stMetric"] {background: #f5f7fa; border: 1px solid #e7ebf0;
        padding: 12px 14px; border-radius: 12px;}
      div[data-testid="stMetricLabel"] p {font-size: 0.82rem;}
      .small-note {color: #657184; font-size: 0.86rem;}
      h1, h2, h3 {letter-spacing: -0.02em;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------- Data loading ---------------------------

REQUIRED_FILES = {
    "historical": "historical_demand.csv",
    "predictions": "predictions_2025.csv",
    "test_metrics": "test_model_metrics.csv",
    "sfs_path": "feature_selection_path.csv",
    "rf_importance": "rf_feature_importance.csv",
    "feature_sets": "feature_sets.json",
}


def get_github_token() -> str:
    """Read the private-repository token from Streamlit Secrets."""
    try:
        token = st.secrets["GITHUB_TOKEN"]
    except Exception as exc:
        raise RuntimeError(
            "The GitHub access token is not configured. Add GITHUB_TOKEN "
            "to this app's Streamlit Secrets settings."
        ) from exc

    if not isinstance(token, str) or not token.strip():
        raise RuntimeError(
            "GITHUB_TOKEN is empty. Add a valid read-only GitHub token "
            "to this app's Streamlit Secrets settings."
        )
    return token.strip()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_private_github_file(file_name: str) -> bytes:
    """Fetch one file from the private data repository through GitHub's API."""
    if file_name not in REQUIRED_FILES.values():
        raise ValueError(f"Unexpected dashboard data filename: {file_name}")

    token = get_github_token()
    encoded_name = quote(file_name, safe="")
    url = f"{GITHUB_API_BASE}/{encoded_name}?ref={GITHUB_BRANCH}"
    request = Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github.raw+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "CNI-Electricity-Demand-Streamlit-App",
        },
        method="GET",
    )

    try:
        with urlopen(request, timeout=60) as response:
            return response.read()
    except HTTPError as exc:
        if exc.code in (401, 403):
            detail = (
                "GitHub rejected the token. Check that it has not expired and "
                "that it has Contents: Read-only access to the private data repository."
            )
        elif exc.code == 404:
            detail = (
                f"GitHub could not find {file_name}. Check that the file is in "
                "the root of the private repository and that the selected branch is main."
            )
        else:
            detail = f"GitHub returned HTTP {exc.code} while retrieving {file_name}."
        raise RuntimeError(detail) from exc
    except URLError as exc:
        raise RuntimeError(
            f"A network error occurred while retrieving {file_name} from GitHub."
        ) from exc


@st.cache_data(ttl=3600, show_spinner=False)
def load_csv(file_name: str) -> pd.DataFrame:
    content = fetch_private_github_file(file_name)
    return pd.read_csv(io.BytesIO(content))


@st.cache_data(ttl=3600, show_spinner=False)
def load_json(file_name: str) -> dict:
    content = fetch_private_github_file(file_name)
    return json.loads(content.decode("utf-8"))


def parse_local_timestamp(series: pd.Series) -> pd.Series:
    """Parse exported offset-aware NZ timestamps and restore NZ local time."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(LOCAL_TZ)


def require_data_files() -> bool:
    """Check that the private-repository credential is configured."""
    try:
        get_github_token()
    except RuntimeError as exc:
        st.error("The dashboard's private data connection is not configured.")
        st.info(str(exc))
        return False
    return True


def metric_values(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    a = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(predicted, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(a) & np.isfinite(p)
    a, p = a[valid], p[valid]
    if len(a) == 0:
        return {"R²": np.nan, "MAE_GWh": np.nan, "MSE_GWh2": np.nan, "RMSE_GWh": np.nan}
    mse = float(np.mean((a - p) ** 2))
    ss_total = float(np.sum((a - np.mean(a)) ** 2))
    r2 = float(1 - np.sum((a - p) ** 2) / ss_total) if ss_total > 0 else np.nan
    return {
        "R²": r2,
        "MAE_GWh": float(np.mean(np.abs(a - p))),
        "MSE_GWh2": mse,
        "RMSE_GWh": float(np.sqrt(mse)),
    }


def apply_date_range(frame: pd.DataFrame, date_range: tuple) -> pd.DataFrame:
    start, end = date_range
    start_ts = pd.Timestamp(start).tz_localize(LOCAL_TZ)
    end_ts = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return frame.loc[
        (frame["timestamp_nz"] >= start_ts)
        & (frame["timestamp_nz"] < end_ts)
    ].copy()


def get_date_range(frame: pd.DataFrame, key: str):
    min_date = frame["timestamp_nz"].min().date()
    max_date = frame["timestamp_nz"].max().date()
    value = st.date_input(
        key,
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        format="DD/MM/YYYY",
    )
    if isinstance(value, tuple) and len(value) == 2:
        return value
    return min_date, max_date


def make_line_chart(frame: pd.DataFrame, x: str, y: str, color: str | None, title: str, y_title: str):
    fig = px.line(
        frame,
        x=x,
        y=y,
        color=color,
        title=title,
        template="plotly_white",
        render_mode="webgl",
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=55, b=10),
        legend_title_text="",
        xaxis_title="",
        yaxis_title=y_title,
        hovermode="x unified",
    )
    return fig


if not require_data_files():
    st.stop()

try:
    with st.spinner("Loading private dashboard data..."):
        history = load_csv(REQUIRED_FILES["historical"]).copy()
        predictions = load_csv(REQUIRED_FILES["predictions"]).copy()
        test_metrics = load_csv(REQUIRED_FILES["test_metrics"]).copy()
        sfs_path = load_csv(REQUIRED_FILES["sfs_path"]).copy()
        rf_importance = load_csv(REQUIRED_FILES["rf_importance"]).copy()
        feature_sets = load_json(REQUIRED_FILES["feature_sets"])
except Exception as exc:
    st.error("The dashboard could not load its private data files.")
    st.info(str(exc))
    st.stop()

for frame in (history, predictions):
    frame["timestamp_nz"] = parse_local_timestamp(frame["timestamp_nz"])
    frame.dropna(subset=["timestamp_nz"], inplace=True)
    frame["year"] = frame["timestamp_nz"].dt.year
    frame["month"] = frame["timestamp_nz"].dt.month
    frame["month_name"] = frame["timestamp_nz"].dt.month_name()
    frame["hour"] = frame["timestamp_nz"].dt.hour

history["Demand (GWh)"] = pd.to_numeric(history["Demand (GWh)"], errors="coerce")
predictions["Actual demand (GWh)"] = pd.to_numeric(predictions["Actual demand (GWh)"], errors="coerce")

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODEL_COLUMNS = {
    "Linear Regression": "Predicted - Linear Regression (GWh)",
    "Decision Tree": "Predicted - Decision Tree (GWh)",
    "Random Forest": "Predicted - Random Forest (GWh)",
    "Stacking Regressor": "Predicted - Stacking Regressor (GWh)",
    "Persistence (1-hour)": "Baseline - Persistence (1-hour) (GWh)",
    "Daily Seasonal Naive (24-hour)": "Baseline - Daily Seasonal Naive (24-hour) (GWh)",
    "Weekly Seasonal Naive (168-hour)": "Baseline - Weekly Seasonal Naive (168-hour) (GWh)",
}
AVAILABLE_MODELS = [name for name, col in MODEL_COLUMNS.items() if col in predictions.columns]

FEATURE_INFO = {
    "hour_sin": ("Temporal", "Cyclical encoding of local hour, representing the time of day."),
    "hour_cos": ("Temporal", "Cyclical encoding of local hour, paired with hour_sin."),
    "day_of_week_sin": ("Temporal", "Cyclical encoding of day of week."),
    "day_of_week_cos": ("Temporal", "Cyclical encoding of day of week, paired with day_of_week_sin."),
    "month_sin": ("Temporal", "Cyclical encoding of month of year."),
    "month_cos": ("Temporal", "Cyclical encoding of month of year, paired with month_sin."),
    "is_weekend": ("Temporal", "Indicates whether the local date is Saturday or Sunday."),
    "is_dst": ("Temporal", "Indicates whether the New Zealand local timestamp is in daylight-saving time."),
    "is_public_holiday": ("Temporal", "Indicates a New Zealand national public holiday, including observed dates."),
    "temperature_lag_1": ("Weather", "Air temperature observation from the previous elapsed hour."),
    "humidity_lag_1": ("Weather", "Relative humidity observation from the previous elapsed hour."),
    "wind_speed_lag_1": ("Weather", "Wind-speed observation from the previous elapsed hour."),
    "generation_lag_1": ("Electricity system", "Electricity generation from the previous elapsed hour."),
    "price_lag_1": ("Electricity market", "Wholesale electricity price from the previous elapsed hour."),
    "demand_lag_1": ("Historical demand", "Electricity demand from one elapsed hour earlier."),
    "demand_lag_24": ("Historical demand", "Electricity demand from 24 elapsed hours earlier."),
    "demand_lag_168": ("Historical demand", "Electricity demand from 168 elapsed hours earlier."),
}


# ------------------------------- Navigation -------------------------------

st.sidebar.title("⚡ CNI Electricity Analytics")
st.sidebar.caption("Hourly electricity demand · Central North Island")
page = st.sidebar.radio(
    "Navigate",
    ["Demand Explorer", "Forecast Performance", "Feature Explorer"],
)
st.sidebar.divider()
st.sidebar.caption("Data: Electricity Authority (EA) and NIWA")
st.sidebar.caption("Study period: 2021–2025 · New Zealand local time")


# ------------------------------ Page 1 -------------------------------------

if page == "Demand Explorer":
    st.title("Electricity Demand Explorer")
    st.markdown("Explore hourly demand across the five-year study period. Compare individual years, multiple years or a custom date range.")

    filter_mode = st.radio(
        "Choose how to select the period",
        ["Select year(s)", "Custom date range"],
        horizontal=True,
    )

    if filter_mode == "Select year(s)":
        available_years = sorted(history["year"].dropna().astype(int).unique().tolist())
        selected_years = st.multiselect(
            "Select one or more years (select all five to compare the full study period)",
            available_years,
            default=available_years,
        )
        if not selected_years:
            st.warning("Select at least one year.")
            st.stop()
        selected = history.loc[history["year"].isin(selected_years)].copy()
        period_label = ", ".join(map(str, selected_years))
    else:
        date_range = get_date_range(history, "Choose date range")
        selected = apply_date_range(history, date_range)
        selected_years = sorted(selected["year"].dropna().astype(int).unique().tolist())
        period_label = f"{date_range[0]} to {date_range[1]}"

    aggregation = st.radio(
        "Demand view",
        ["Hourly", "Daily total", "Monthly average hourly demand"],
        horizontal=True,
    )

    demand = selected.dropna(subset=["Demand (GWh)"]).copy()
    if demand.empty:
        st.warning("No valid demand observations are available for this selection.")
        st.stop()

    total_energy = demand["Demand (GWh)"].sum()
    average_hourly = demand["Demand (GWh)"].mean()
    peak_hourly = demand["Demand (GWh)"].max()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", f"{len(demand):,}")
    c2.metric("Average hourly demand", f"{average_hourly:.4f} GWh")
    c3.metric("Maximum hourly demand", f"{peak_hourly:.4f} GWh")
    c4.metric("Total energy consumed", f"{total_energy:,.2f} GWh")
    st.caption(f"Selected period: {period_label}. Total energy is the sum of the available hourly GWh observations in the selected period.")

    if aggregation == "Hourly":
        fig = make_line_chart(
            demand,
            "timestamp_nz",
            "Demand (GWh)",
            None,
            "Hourly electricity demand",
            "Demand (GWh per hour)",
        )
        st.plotly_chart(fig, use_container_width=True)
    elif aggregation == "Daily total":
        demand["local_date"] = demand["timestamp_nz"].dt.date
        daily = demand.groupby("local_date", as_index=False)["Demand (GWh)"].sum()
        fig = make_line_chart(
            daily,
            "local_date",
            "Demand (GWh)",
            None,
            "Daily electricity consumption",
            "Daily total demand (GWh)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        demand["month_name"] = pd.Categorical(
            demand["timestamp_nz"].dt.month_name().str[:3],
            categories=MONTH_ORDER,
            ordered=True,
        )
        monthly = (
            demand.groupby(["year", "month", "month_name"], observed=False, as_index=False)["Demand (GWh)"]
            .mean()
        )
        fig = px.line(
            monthly,
            x="month_name",
            y="Demand (GWh)",
            color="year",
            markers=True,
            category_orders={"month_name": MONTH_ORDER},
            title="Monthly average hourly demand by year",
            template="plotly_white",
        )
        fig.update_layout(margin=dict(l=10, r=10, t=55, b=10), xaxis_title="Month", yaxis_title="Average hourly demand (GWh)", legend_title="Year")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Compare seasonal and daily demand profiles")
    left, right = st.columns(2)
    with left:
        demand_month = demand.copy()
        demand_month["month_label"] = pd.Categorical(
            demand_month["timestamp_nz"].dt.month_name().str[:3],
            categories=MONTH_ORDER,
            ordered=True,
        )
        month_profile = (
            demand_month.groupby(["year", "month_label"], observed=False, as_index=False)["Demand (GWh)"]
            .mean()
        )
        fig_month = px.line(
            month_profile,
            x="month_label",
            y="Demand (GWh)",
            color="year",
            markers=True,
            category_orders={"month_label": MONTH_ORDER},
            title="Seasonal profile: monthly average demand",
            template="plotly_white",
        )
        fig_month.update_layout(margin=dict(l=5, r=5, t=50, b=5), xaxis_title="Month", yaxis_title="Average hourly demand (GWh)", legend_title="Year")
        st.plotly_chart(fig_month, use_container_width=True)
    with right:
        demand_hour = demand.groupby(["year", "hour"], as_index=False)["Demand (GWh)"].mean()
        fig_hour = px.line(
            demand_hour,
            x="hour",
            y="Demand (GWh)",
            color="year",
            markers=True,
            title="Average demand by local clock hour",
            template="plotly_white",
        )
        fig_hour.update_layout(margin=dict(l=5, r=5, t=50, b=5), xaxis_title="Local hour (00–23)", yaxis_title="Average hourly demand (GWh)", legend_title="Year")
        fig_hour.update_xaxes(dtick=2)
        st.plotly_chart(fig_hour, use_container_width=True)

    st.subheader("Weekday versus weekend demand profile")
    demand_daytype = demand.copy()
    demand_daytype["day_type"] = np.where(
        demand_daytype["timestamp_nz"].dt.dayofweek < 5, "Weekday", "Weekend"
    )
    daytype_profile = (
        demand_daytype.groupby(["day_type", "hour"], as_index=False)["Demand (GWh)"]
        .mean()
    )
    fig_daytype = px.line(
        daytype_profile,
        x="hour",
        y="Demand (GWh)",
        color="day_type",
        markers=True,
        category_orders={"day_type": ["Weekday", "Weekend"]},
        title="Average demand by local clock hour: weekdays and weekends",
        template="plotly_white",
    )
    fig_daytype.update_layout(
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis_title="Local hour (00–23)",
        yaxis_title="Average hourly demand (GWh)",
        legend_title="Day type",
    )
    fig_daytype.update_xaxes(dtick=2)
    st.plotly_chart(fig_daytype, use_container_width=True)

    st.subheader("Other system and weather indicators")
    available_indicators = [
        c for c in [
            "Generation (GWh)", "Price ($/MWh)",
            "Air temperature (dry bulb) [Deg C]",
            "Relative humidity [%]", "Speed [m/s]"
        ] if c in selected.columns
    ]
    if available_indicators:
        indicator = st.selectbox("Choose an additional variable", available_indicators)
        indicator_frequency = st.radio(
            "Aggregation",
            ["Hourly", "Daily", "Monthly"],
            horizontal=True,
            key="indicator_frequency",
        )
        indicator_data = selected.dropna(subset=[indicator]).copy()

        if indicator_frequency == "Hourly":
            indicator_plot = indicator_data[["timestamp_nz", indicator]].copy()
            x_col = "timestamp_nz"
            y_label = indicator
            indicator_title = f"Hourly {indicator}"

        elif indicator_frequency == "Daily":
            indicator_data["local_date"] = indicator_data["timestamp_nz"].dt.date
            if indicator == "Generation (GWh)":
                indicator_plot = indicator_data.groupby("local_date", as_index=False)[indicator].sum()
                y_label = "Daily generation (GWh)"
                indicator_title = "Daily total electricity generation"
            else:
                indicator_plot = indicator_data.groupby("local_date", as_index=False)[indicator].mean()
                y_label = f"Daily average {indicator}"
                indicator_title = f"Daily average: {indicator}"
            x_col = "local_date"

        else:
            indicator_data["month_start"] = (
                indicator_data["timestamp_nz"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
            )
            if indicator == "Generation (GWh)":
                generation_month_method = st.radio(
                    "Monthly generation measure",
                    ["Monthly total", "Monthly average hourly generation"],
                    horizontal=True,
                    key="generation_month_method",
                )
                aggregation_method = "sum" if generation_month_method == "Monthly total" else "mean"
                indicator_plot = (
                    indicator_data.groupby("month_start", as_index=False)[indicator]
                    .agg(aggregation_method)
                )
                y_label = "Generation (GWh)" if aggregation_method == "sum" else "Average hourly generation (GWh)"
                indicator_title = generation_month_method + " by month"
            else:
                indicator_plot = indicator_data.groupby("month_start", as_index=False)[indicator].mean()
                y_label = f"Monthly average {indicator}"
                indicator_title = f"Monthly average: {indicator}"
            x_col = "month_start"

        fig_indicator = px.line(
            indicator_plot,
            x=x_col,
            y=indicator,
            title=indicator_title,
            template="plotly_white",
        )
        fig_indicator.update_layout(
            margin=dict(l=10, r=10, t=55, b=10),
            xaxis_title="",
            yaxis_title=y_label,
        )
        st.plotly_chart(fig_indicator, use_container_width=True)
        if indicator == "Generation (GWh)":
            st.caption("Generation is summed for daily totals and monthly totals. The monthly average option reports mean hourly generation. No summation is applied to price or weather measurements.")
        else:
            st.caption("Price and weather measurements are averaged over the selected daily or monthly period. Their values are not summed.")


# ------------------------------ Page 2 -------------------------------------

elif page == "Forecast Performance":
    st.title("Forecast Performance")
    st.markdown("Explore the final 2025 test predictions. The models were selected using the 2024 validation period and retrained on 2021–2024 before testing.")

    model = st.selectbox("Choose a model or benchmark", AVAILABLE_MODELS, index=AVAILABLE_MODELS.index("Random Forest") if "Random Forest" in AVAILABLE_MODELS else 0)
    date_range = get_date_range(predictions, "Choose 2025 test period")
    selected = apply_date_range(predictions, date_range)
    prediction_col = MODEL_COLUMNS[model]
    selected = selected.dropna(subset=["Actual demand (GWh)", prediction_col]).copy()

    if selected.empty:
        st.warning("No complete predictions are available for this date range.")
        st.stop()

    metrics = metric_values(selected["Actual demand (GWh)"], selected[prediction_col])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{metrics['R²']:.5f}" if np.isfinite(metrics["R²"]) else "N/A")
    c2.metric("MAE", f"{metrics['MAE_GWh'] * 1000:.2f} MWh")
    c3.metric("MSE", f"{metrics['MSE_GWh2']:.6f} GWh²")
    c4.metric("RMSE", f"{metrics['RMSE_GWh'] * 1000:.2f} MWh")
    st.caption(f"Metrics are recalculated for the selected dates: {date_range[0]} to {date_range[1]}. For the full-year result, select the entire 2025 test period.")

    plot_frequency = st.radio(
        "Chart resolution",
        ["Hourly", "Daily total", "Monthly average hourly"],
        horizontal=True,
        key="forecast_plot_frequency",
    )
    plot_selected = selected.copy()
    if plot_frequency == "Daily total":
        plot_selected["local_date"] = plot_selected["timestamp_nz"].dt.date
        plot_selected = plot_selected.groupby("local_date", as_index=False)[
            ["Actual demand (GWh)", prediction_col]
        ].sum()
        plot_x = "local_date"
        plot_title_suffix = "daily total"
    elif plot_frequency == "Monthly average hourly":
        plot_selected["month_start"] = (
            plot_selected["timestamp_nz"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
        )
        plot_selected = plot_selected.groupby("month_start", as_index=False)[
            ["Actual demand (GWh)", prediction_col]
        ].mean()
        plot_x = "month_start"
        plot_title_suffix = "monthly average hourly"
    else:
        plot_x = "timestamp_nz"
        plot_title_suffix = "hourly"

    chart_data = plot_selected[[plot_x, "Actual demand (GWh)", prediction_col]].melt(
        id_vars=plot_x, var_name="Series", value_name="Demand (GWh)"
    ).rename(columns={plot_x: "plot_time"})
    chart_data["Series"] = chart_data["Series"].replace({prediction_col: model})
    fig = px.line(
        chart_data, x="plot_time", y="Demand (GWh)", color="Series",
        title=f"Actual versus predicted {plot_title_suffix} demand: {model}",
        template="plotly_white", render_mode="webgl"
    )
    fig.update_layout(margin=dict(l=10, r=10, t=55, b=10), xaxis_title="", yaxis_title="Demand (GWh)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The performance metrics and error diagnostics above/below are calculated from the selected hourly observations, even when the main chart is aggregated to daily or monthly values.")

    selected["Prediction error (GWh)"] = selected[prediction_col] - selected["Actual demand (GWh)"]
    left, right = st.columns(2)
    with left:
        fig_error = px.line(
            selected, x="timestamp_nz", y="Prediction error (GWh)",
            title="Prediction error over time", template="plotly_white"
        )
        fig_error.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_error.update_layout(margin=dict(l=5, r=5, t=50, b=5), xaxis_title="", yaxis_title="Predicted − actual (GWh)")
        st.plotly_chart(fig_error, use_container_width=True)
    with right:
        fig_hist = px.histogram(
            selected, x="Prediction error (GWh)", nbins=45,
            title="Distribution of prediction errors", template="plotly_white"
        )
        fig_hist.add_vline(x=0, line_dash="dash", line_color="gray")
        fig_hist.update_layout(margin=dict(l=5, r=5, t=50, b=5), xaxis_title="Predicted − actual (GWh)", yaxis_title="Frequency")
        st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Compare all models on the selected dates")
    comparison_rows = []
    date_start = pd.Timestamp(date_range[0]).tz_localize(LOCAL_TZ)
    date_end = (pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    comparison_data = predictions.loc[
        (predictions["timestamp_nz"] >= date_start)
        & (predictions["timestamp_nz"] < date_end)
    ].copy()
    common_columns = [MODEL_COLUMNS[name] for name in AVAILABLE_MODELS]
    comparison_data = comparison_data.dropna(
        subset=["Actual demand (GWh)"] + common_columns
    )
    for model_name in AVAILABLE_MODELS:
        col = MODEL_COLUMNS[model_name]
        valid = comparison_data[["Actual demand (GWh)", col]]
        values = metric_values(valid["Actual demand (GWh)"], valid[col])
        comparison_rows.append({
            "Model": model_name,
            "R²": values["R²"],
            "MAE (MWh)": values["MAE_GWh"] * 1000,
            "RMSE (MWh)": values["RMSE_GWh"] * 1000,
        })
    comparison = pd.DataFrame(comparison_rows).sort_values("RMSE (MWh)")
    st.dataframe(comparison.style.format({"R²": "{:.5f}", "MAE (MWh)": "{:.2f}", "RMSE (MWh)": "{:.2f}"}), use_container_width=True, hide_index=True)

    with st.expander("Show official full-year 2025 test metrics"):
        st.dataframe(test_metrics, use_container_width=True, hide_index=True)


# ------------------------------ Page 3 -------------------------------------

else:
    st.title("Feature Explorer")
    st.markdown("Explore the 17 candidate predictors, how Sequential Forward Feature Selection ranked them, and how the final Random Forest distributed feature importance.")

    st.markdown(
        "Use the selector to inspect predictors in the order they entered the Sequential Forward Selection experiment, "
        "or rank them by their importance in the final fitted Random Forest. These are two different measures."
    )
    ranking_method = st.radio(
        "Choose predictor ranking",
        ["Sequential Forward Selection order", "Random Forest feature importance"],
        horizontal=True,
    )

    count = st.slider("Number of predictors to inspect", min_value=1, max_value=17, value=14, step=1)

    if ranking_method == "Sequential Forward Selection order":
        ordered = sfs_path.sort_values("Number of features").copy()
        selected_features = ordered.head(count)["Feature added"].tolist()
        selected_features = [str(x) for x in selected_features]
        chosen_row = ordered.loc[ordered["Number of features"] == count].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Predictors selected", f"{count} / 17")
        b.metric("2024 validation R²", f"{chosen_row['Validation R²']:.4f}")
        c.metric("2024 validation RMSE", f"{chosen_row['Validation RMSE']:.5f} GWh")
        st.info(
            "Sequential Forward Feature Selection added one predictor at a time, choosing the feature that "
            "improved the Linear Regression validation result most at each step. The R² and RMSE shown here "
            "come from that 2024 validation experiment; they are not newly trained Random Forest results."
        )
    else:
        ordered = rf_importance.sort_values("Importance", ascending=False).copy()
        selected_features = ordered.head(count)["Feature"].astype(str).tolist()
        selected_share = ordered.head(count)["Importance"].sum() * 100
        a, b = st.columns(2)
        a.metric("Predictors selected", f"{count} / 17")
        b.metric("Combined RF importance share", f"{selected_share:.1f}%")
        st.info(
            "The selected list is ranked by impurity-based feature importance from the final Random Forest fitted "
            "on 2021–2024. These scores describe how the fitted trees used predictors to reduce prediction error "
            "at their splits. Changing this slider does not retrain the model or produce new prediction metrics."
        )

    st.subheader(f"Selected predictors ({len(selected_features)})")
    selected_table = pd.DataFrame({"Feature": selected_features})
    selected_table["Category"] = selected_table["Feature"].map(lambda x: FEATURE_INFO.get(x, ("Other", ""))[0])
    selected_table["Description"] = selected_table["Feature"].map(lambda x: FEATURE_INFO.get(x, ("Other", "Description not available."))[1])
    st.dataframe(selected_table, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Random Forest feature importance")
        importance_view = st.radio(
            "Importance view",
            ["Individual predictors", "Grouped cyclical features"],
            horizontal=True,
            key="importance_view",
        )
        importance_plot = rf_importance.copy()
        if importance_view == "Grouped cyclical features":
            cyclical_groups = {
                "hour_sin": "Hour of day (sin + cos)",
                "hour_cos": "Hour of day (sin + cos)",
                "day_of_week_sin": "Day of week (sin + cos)",
                "day_of_week_cos": "Day of week (sin + cos)",
                "month_sin": "Month of year (sin + cos)",
                "month_cos": "Month of year (sin + cos)",
            }
            importance_plot["Display feature"] = importance_plot["Feature"].map(
                lambda x: cyclical_groups.get(x, x)
            )
            importance_plot = (
                importance_plot.groupby("Display feature", as_index=False)["Importance"].sum()
                .rename(columns={"Display feature": "Feature"})
            )
        importance_plot = importance_plot.sort_values("Importance", ascending=True).copy()
        importance_plot["Importance (%)"] = importance_plot["Importance"] * 100
        importance_plot["Category"] = importance_plot["Feature"].map(lambda x: FEATURE_INFO.get(x, ("Temporal group" if "(sin + cos)" in x else "Other", ""))[0])
        fig_importance = px.bar(
            importance_plot,
            x="Importance (%)", y="Feature", color="Category", orientation="h",
            title="Random Forest feature importance", template="plotly_white"
        )
        fig_importance.update_layout(margin=dict(l=5, r=5, t=50, b=5), yaxis_title="", xaxis_title="Feature importance (%)", legend_title="Category")
        st.plotly_chart(fig_importance, use_container_width=True)
    with right:
        st.subheader("Performance as predictors are added")
        curve = sfs_path.sort_values("Number of features")
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(
            x=curve["Number of features"], y=curve["Validation RMSE"],
            mode="lines+markers", name="Validation RMSE (GWh)"
        ))
        fig_curve.add_vline(x=count, line_dash="dash", line_color="#D97706")
        fig_curve.update_layout(
            title="Sequential feature-selection validation RMSE",
            template="plotly_white", margin=dict(l=5, r=5, t=50, b=5),
            xaxis_title="Number of predictors", yaxis_title="Validation RMSE (GWh)",
        )
        st.plotly_chart(fig_curve, use_container_width=True)

    st.caption(
        "Feature importance describes predictive contribution within this fitted model; it does not establish a causal effect. "
        "Grouped cyclical importance sums the paired sine and cosine components for hour, weekday and month. "
        "Sequential feature-selection scores reflect the 2024 validation experiment and may be optimistic because that period informed feature selection. "
        "Changing the predictor slider explores previously calculated rankings and does not retrain a model."
    )


st.sidebar.divider()
st.sidebar.caption("Research prototype · Not a live system-operator forecasting service")
