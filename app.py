
import sys
import sqlite3
import subprocess
import logging

from pathlib import Path
from datetime import timedelta

import pandas as pd
import streamlit as st
import plotly.express as px


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ORION | Pricing Intelligence",
    page_icon="🌌",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "orion.db"


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

@st.cache_resource
def initialize_database():

    for script in [
        "init_db.py",
        "generate_data.py"
    ]:

        subprocess.run(
            [
                sys.executable,
                str(PROJECT_DIR / script)
            ],
            cwd=PROJECT_DIR,
            check=True
        )

    with sqlite3.connect(DB_PATH) as connection:

        dates = connection.execute(
            "SELECT COUNT(*) FROM stay_dates"
        ).fetchone()[0]

        bookings = connection.execute(
            "SELECT COUNT(*) FROM bookings"
        ).fetchone()[0]

    if dates == 0 or bookings == 0:

        raise RuntimeError(
            "ORION database contains no simulation data."
        )

    return True


try:

    with st.spinner("Initializing ORION database..."):

        initialize_database()

except Exception:

    logging.exception(
        "ORION database initialization failed"
    )

    st.error(
        "Unable to initialize ORION database. "
        "Please check the application logs."
    )

    st.stop()


# ==========================================
# IMPORT ORION ENGINES
# ==========================================

from booking_pace import (
    get_pickup,
    compare_booking_pace
)

from revenue_forecast import (
    generate_revenue_forecast
)

from forecast import AS_OF_DATE

from pricing_engine import (
    simulate_price,
    summarize_scenario
)

from scenario_simulator import (
    compare_scenarios,
    sensitivity_analysis
)

END_DATE = AS_OF_DATE + timedelta(days=89)


# ==========================================
# LOAD AND CACHE FORECAST
# ==========================================

@st.cache_data(show_spinner=False)
def load_forecast():

    return generate_revenue_forecast()


@st.cache_data(show_spinner=False)
def load_pickup(start, end, days):

    return get_pickup(
        AS_OF_DATE,
        start,
        end,
        pickup_days=days
    )


@st.cache_data(show_spinner=False)
def load_pace(stay_date):

    return compare_booking_pace(stay_date)


try:

    with st.spinner("Training ORION predictive models..."):

        (
            full_forecast,
            demand_metrics,
            revenue_metrics,
            validation
        ) = load_forecast()

except Exception:

    logging.exception("ORION forecast failed")

    st.error(
        "Unable to generate the forecast. "
        "Please check the application logs."
    )

    st.stop()


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def money(value):

    return f"€{value:,.2f}"


def compact_money(value):

    if abs(value) >= 1_000_000:

        return f"€{value / 1_000_000:.2f}M"

    if abs(value) >= 1_000:

        return f"€{value / 1_000:.1f}K"

    return money(value)


def show_table(data, labels=None):

    table = data.copy()

    numeric = table.select_dtypes(
        include="number"
    ).columns

    table[numeric] = table[numeric].round(2)

    if labels:

        table = table.rename(columns=labels)

    st.dataframe(
        table,
        hide_index=True,
        width="stretch"
    )


def download_report(data, filename):

    csv = data.to_csv(
        index=False,
        sep=";",
        decimal=","
    ).encode("utf-8-sig")

    st.download_button(
        label="Download CSV report",
        data=csv,
        file_name=filename,
        mime="text/csv"
    )


CHART_LABELS = {
    "otb_rooms": "On The Books",
    "stly_rooms": "Same Time Last Year",
    "forecast_rooms": "Forecast Rooms",
    "capacity": "Hotel Capacity",
    "actual_rooms": "Actual Rooms",
    "otb_revenue": "On The Books Revenue",
    "forecast_revenue": "Forecast Revenue",
    "scenario_revenue": "Scenario Revenue",
    "actual_revenue": "Actual Revenue",
    "estimated_new_adr": "Base New ADR",
    "scenario_new_adr": "Recommended New ADR"
}


def line_chart(data, x, y, labels=None):

    chart_data = data.rename(
        columns=CHART_LABELS
    )

    if isinstance(y, list):

        chart_y = [
            CHART_LABELS.get(column, column)
            for column in y
        ]

    else:

        chart_y = CHART_LABELS.get(y, y)

    fig = px.line(
        chart_data,
        x=x,
        y=chart_y,
        labels=labels or {},
        color_discrete_sequence=[
            "#a78bfa",
            "#38bdf8",
            "#94a3b8",
            "#34d399"
        ]
    )

    fig.update_layout(
        legend_title_text="",
        margin=dict(l=10, r=10, t=30, b=10)
    )

    st.plotly_chart(fig)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("ORION")

st.sidebar.caption(
    "HOSPITALITY PREDICTIVE INTELLIGENCE"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Booking Pace",
        "Pickup Analysis",
        "Demand Forecast",
        "Revenue Forecast",
        "Dynamic Pricing",
        "Scenario Simulator"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Filters")

date_range = st.sidebar.date_input(
    "Forecast date range",
    value=(AS_OF_DATE, END_DATE),
    min_value=AS_OF_DATE,
    max_value=END_DATE
)

if len(date_range) != 2:

    st.info("Please select a complete date range.")
    st.stop()

start_date, end_date = date_range

forecast = full_forecast[
    full_forecast["stay_date"].between(
        pd.Timestamp(start_date),
        pd.Timestamp(end_date)
    )
].copy()

if forecast.empty:

    st.warning("No forecast data for this period.")
    st.stop()

st.sidebar.divider()

st.sidebar.caption(
    f"Simulation date: {AS_OF_DATE}"
)

st.sidebar.caption(
    "The Atlas Hotel | Lisbon"
)

st.sidebar.caption(
    "180 rooms · Synthetic data"
)

st.sidebar.caption(
    "ORION v0.1 | Predictive RMS Prototype"
)


# ==========================================
# EXECUTIVE METRICS
# ==========================================

capacity = forecast["capacity"].sum()

otb_rooms = forecast["otb_rooms"].sum()

forecast_rooms = (
    forecast["forecast_rooms"].sum()
)

otb_revenue = (
    forecast["otb_revenue"].sum()
)

forecast_revenue = (
    forecast["forecast_revenue"].sum()
)

forecast_occupancy = (
    forecast_rooms / capacity * 100
)

scenarios, optimized = compare_scenarios(
    forecast
)

optimized_summary = summarize_scenario(
    optimized
)

st.title(
    "ORION | Forecasting & Pricing Intelligence"
)

st.caption(
    "Hotel Demand Forecasting · Revenue Optimization "
    "· Synthetic Data"
)

grid = st.grid(
    4,
    min_column_width=250
)

grid.metric(
    "Forecast Occupancy",
    f"{forecast_occupancy:.2f}%",
    delta=f"{(forecast_rooms - otb_rooms):+,} room nights",
    border=True
)

grid.metric(
    "Forecast Revenue",
    compact_money(forecast_revenue),
    border=True
)

grid.metric(
    "Optimized Revenue",
    compact_money(optimized_summary["revenue"]),
    border=True
)

grid.metric(
    "Potential Revenue Uplift",
    compact_money(optimized_summary["uplift"]),
    delta=f"{optimized_summary['uplift_pct']:+.2f}%",
    border=True
)

st.divider()


# ==========================================
# EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    st.header("Executive Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "OTB Occupancy",
        f"{otb_rooms / capacity * 100:.2f}%"
    )

    c2.metric(
        "Forecast ADR",
        money(
            forecast_revenue / forecast_rooms
            if forecast_rooms else 0
        )
    )

    c3.metric(
        "Forecast RevPAR",
        money(forecast_revenue / capacity)
    )

    st.subheader("Occupancy Outlook")

    line_chart(
        forecast,
        "stay_date",
        ["otb_rooms", "forecast_rooms"],
        {
            "stay_date": "Stay date",
            "value": "Room nights",
            "variable": "Measure"
        }
    )

    st.subheader("Revenue Outlook")

    revenue_chart = forecast[
        [
            "stay_date",
            "otb_revenue",
            "forecast_revenue"
        ]
    ].merge(
        optimized[
            ["stay_date", "scenario_revenue"]
        ],
        on="stay_date"
    )

    line_chart(
        revenue_chart,
        "stay_date",
        [
            "otb_revenue",
            "forecast_revenue",
            "scenario_revenue"
        ],
        {
            "stay_date": "Stay date",
            "value": "Revenue (€)"
        }
    )

    st.subheader("Predictive Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Demand MAE",
        f"{demand_metrics['mae']:.2f} rooms"
    )

    c2.metric(
        "Revenue WAPE",
        f"{revenue_metrics['revenue_wape']:.2f}%"
    )

    c3.metric(
        "Revenue Bias",
        f"{revenue_metrics['revenue_bias']:+.2f}%"
    )

    st.caption(
        "Model evaluation uses a fixed historical "
        "90-day synthetic backtest."
    )


# ==========================================
# BOOKING PACE
# ==========================================

elif page == "Booking Pace":

    st.header("Booking Pace & STLY")

    selected_date = st.date_input(
        "Select stay date",
        value=start_date,
        min_value=start_date,
        max_value=end_date
    )

    pace = load_pace(selected_date)

    if pace.empty:

        st.warning("No booking pace data available.")
        st.stop()

    current = pace.iloc[-1]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "On The Books",
        int(current["otb_rooms"])
    )

    c2.metric(
        "Same Time Last Year",
        int(current["stly_rooms"])
    )

    c3.metric(
        "Room Nights Variance",
        f"{current['rooms_variance']:+.0f}"
    )

    chart_data = pace.rename(
        columns=CHART_LABELS
    )

    fig = px.line(
        chart_data,
        x="lead_days",
        y=[
            "On The Books",
            "Same Time Last Year"
        ],
        labels={
            "lead_days": "Days before arrival",
            "value": "Room nights",
            "variable": "Year"
        },
        color_discrete_sequence=[
            "#a78bfa",
            "#94a3b8"
        ]
    )

    fig.update_xaxes(
        autorange="reversed"
    )

    st.plotly_chart(fig)

    st.caption(
        "Comparison at equivalent booking lead times. "
        "Future booking activity is excluded."
    )

    show_table(pace)

    download_report(
        pace,
        "orion_booking_pace.csv"
    )


# ==========================================
# PICKUP ANALYSIS
# ==========================================

elif page == "Pickup Analysis":

    st.header("Pickup Analysis")

    pickup_days = st.selectbox(
        "Pickup window",
        [1, 3, 7, 14, 30],
        index=2
    )

    pickup = load_pickup(
        start_date,
        end_date,
        pickup_days
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Net Room Nights Pickup",
        f"{pickup['pickup_rooms'].sum():+,}"
    )

    c2.metric(
        "Net Revenue Pickup",
        money(
            pickup["pickup_revenue"].sum()
        )
    )

    st.subheader("Daily Net Room Pickup")

    fig = px.bar(
        pickup,
        x="stay_date",
        y="pickup_rooms",
        color_discrete_sequence=["#a78bfa"],
        labels={
            "stay_date": "Stay date",
            "pickup_rooms": "Net room nights"
        }
    )

    st.plotly_chart(fig)

    st.subheader("Daily Net Revenue Pickup")

    fig = px.bar(
        pickup,
        x="stay_date",
        y="pickup_revenue",
        color_discrete_sequence=["#38bdf8"],
        labels={
            "stay_date": "Stay date",
            "pickup_revenue": "Net revenue (€)"
        }
    )

    st.plotly_chart(fig)

    show_table(pickup)

    download_report(
        pickup,
        "orion_pickup.csv"
    )


# ==========================================
# DEMAND FORECAST
# ==========================================

elif page == "Demand Forecast":

    st.header("Demand Forecast")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Forecast Room Nights",
        f"{forecast_rooms:,}"
    )

    c2.metric(
        "Expected Net Pickup",
        f"{forecast_rooms - otb_rooms:+,}"
    )

    c3.metric(
        "Remaining Inventory",
        f"{capacity - forecast_rooms:,}"
    )

    st.subheader("Predicted Occupancy")

    line_chart(
        forecast,
        "stay_date",
        ["otb_rooms", "forecast_rooms", "capacity"],
        {
            "stay_date": "Stay date",
            "value": "Rooms"
        }
    )

    st.subheader("Model Validation")

    st.caption(
        "Historical 90-day backtest, independent "
        "of the selected forecast date range."
    )

    benchmark = pd.DataFrame({
        "Model": [
            "OTB Baseline",
            "Seasonal Baseline",
            "ORION Ridge Regression"
        ],
        "MAE": [
            demand_metrics["baseline_mae"],
            demand_metrics["seasonal_mae"],
            demand_metrics["mae"]
        ]
    })

    fig = px.bar(
        benchmark,
        x="Model",
        y="MAE",
        text_auto=".2f",
        color_discrete_sequence=["#a78bfa"]
    )

    st.plotly_chart(fig)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{demand_metrics['mae']:.2f} rooms"
    )

    c2.metric(
        "RMSE",
        f"{demand_metrics['rmse']:.2f} rooms"
    )

    c3.metric(
        "Occupancy Error",
        f"{demand_metrics['occupancy_error']:.2f} pp"
    )

    line_chart(
        validation,
        "stay_date",
        ["actual_rooms", "forecast_rooms"]
    )

    columns = [
        "stay_date",
        "otb_rooms",
        "forecast_rooms",
        "forecast_occupancy",
        "expected_net_pickup",
        "remaining_inventory"
    ]

    show_table(forecast[columns])

    download_report(
        forecast[columns],
        "orion_demand_forecast.csv"
    )


# ==========================================
# REVENUE FORECAST
# ==========================================

elif page == "Revenue Forecast":

    st.header("Revenue Forecast")

    cancellation_loss = forecast[
        "cancellation_revenue_loss"
    ].sum()

    new_revenue = forecast[
        "expected_new_revenue"
    ].sum()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "On The Books Revenue",
        money(otb_revenue)
    )

    c2.metric(
        "Expected Cancellation Loss",
        money(cancellation_loss)
    )

    c3.metric(
        "Expected New Revenue",
        money(new_revenue)
    )

    st.subheader("Projected Revenue")

    line_chart(
        forecast,
        "stay_date",
        ["otb_revenue", "forecast_revenue"]
    )

    st.subheader("Revenue Composition")

    composition = pd.DataFrame({
        "Source": [
            "Retained Booking Revenue",
            "New Booking Revenue"
        ],
        "Revenue": [
            forecast["retained_revenue"].sum(),
            new_revenue
        ]
    })

    fig = px.pie(
        composition,
        names="Source",
        values="Revenue",
        hole=0.55,
        color_discrete_sequence=[
            "#a78bfa",
            "#38bdf8"
        ]
    )

    st.plotly_chart(fig)

    st.subheader("Revenue Model Validation")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Revenue MAE",
        money(revenue_metrics["revenue_mae"])
    )

    c2.metric(
        "Revenue WAPE",
        f"{revenue_metrics['revenue_wape']:.2f}%"
    )

    c3.metric(
        "Revenue Bias",
        f"{revenue_metrics['revenue_bias']:+.2f}%"
    )

    line_chart(
        validation,
        "stay_date",
        ["actual_revenue", "forecast_revenue"]
    )

    columns = [
        "stay_date",
        "otb_revenue",
        "cancellation_revenue_loss",
        "expected_new_revenue",
        "forecast_revenue",
        "forecast_adr",
        "forecast_revpar"
    ]

    show_table(forecast[columns])

    download_report(
        forecast[columns],
        "orion_revenue_forecast.csv"
    )


# ==========================================
# DYNAMIC PRICING
# ==========================================

elif page == "Dynamic Pricing":

    st.header("Dynamic Pricing Engine")

    st.caption(
        "Daily recommendations for future bookings "
        "under simulated price elasticity assumptions."
    )

    c1, c2, c3 = st.columns(3)

    for column, action in zip(
        [c1, c2, c3],
        ["Increase", "Maintain", "Decrease"]
    ):

        days = (
            optimized["pricing_action"] == action
        ).sum()

        column.metric(
            action,
            f"{days} days"
        )

    st.subheader("Daily Rate Recommendations")

    line_chart(
        optimized,
        "stay_date",
        ["estimated_new_adr", "scenario_new_adr"],
        {
            "stay_date": "Stay date",
            "value": "Estimated new booking ADR (€)"
        }
    )

    st.subheader("Potential Daily Revenue Uplift")

    fig = px.bar(
        optimized,
        x="stay_date",
        y="revenue_uplift",
        color_discrete_sequence=["#34d399"]
    )

    st.plotly_chart(fig)

    action_filter = st.selectbox(
        "Filter pricing recommendations",
        [
            "All",
            "Increase",
            "Maintain",
            "Decrease"
        ]
    )

    recommendations = optimized.copy()

    if action_filter != "All":

        recommendations = recommendations[
            recommendations["pricing_action"]
            == action_filter
        ]

    columns = [
        "stay_date",
        "forecast_occupancy",
        "estimated_new_adr",
        "scenario_new_adr",
        "price_change_pct",
        "pricing_action",
        "scenario_revenue",
        "revenue_uplift"
    ]

    show_table(
        recommendations[columns],
        {
            "stay_date": "Stay Date",
            "forecast_occupancy": "Forecast Occ. %",
            "estimated_new_adr": "Base New ADR",
            "scenario_new_adr": "Recommended New ADR",
            "price_change_pct": "Change %",
            "pricing_action": "Action",
            "scenario_revenue": "Projected Revenue",
            "revenue_uplift": "Potential Uplift"
        }
    )

    download_report(
        recommendations[columns],
        "orion_pricing_recommendations.csv"
    )


# ==========================================
# SCENARIO SIMULATOR
# ==========================================

elif page == "Scenario Simulator":

    st.header("Scenario Simulator")

    st.caption(
        "Explore pricing strategies without modifying "
        "existing reservation rates."
    )

    price_change = st.slider(
        "Price adjustment (%)",
        min_value=-15,
        max_value=15,
        value=5,
        step=1
    )

    multiplier = st.slider(
        "Price elasticity multiplier",
        min_value=0.5,
        max_value=1.5,
        value=1.0,
        step=0.1
    )

    custom = simulate_price(
        forecast,
        price_change,
        multiplier
    )

    custom_summary = summarize_scenario(custom)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Scenario Revenue",
        compact_money(custom_summary["revenue"]),
        delta=f"{custom_summary['uplift_pct']:+.2f}%"
    )

    c2.metric(
        "Scenario Occupancy",
        f"{custom_summary['occupancy']:.2f}%"
    )

    c3.metric(
        "Scenario ADR",
        money(custom_summary["adr"])
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Scenario RevPAR",
        money(custom_summary["revpar"])
    )

    c2.metric(
        "Expected Room Nights",
        f"{custom_summary['rooms']:,.1f}"
    )

    c3.metric(
        "Revenue Impact",
        money(custom_summary["uplift"])
    )

    st.subheader("Baseline vs. Custom Strategy")

    line_chart(
        custom,
        "stay_date",
        ["forecast_revenue", "scenario_revenue"]
    )

    st.subheader("Strategy Comparison")

    comparison, alternative = compare_scenarios(
        forecast,
        multiplier
    )

    fig = px.bar(
        comparison,
        x="strategy",
        y="revenue",
        color="strategy"
    )

    fig.update_layout(
        showlegend=False
    )

    st.plotly_chart(fig)

    columns = [
        "strategy",
        "occupancy",
        "adr",
        "revpar",
        "revenue",
        "uplift",
        "uplift_pct",
        "revenue_rank"
    ]

    show_table(comparison[columns])

    st.subheader("Elasticity Sensitivity Analysis")

    st.caption(
        "Original dynamic pricing recommendations "
        "tested under three alternative assumptions."
    )

    sensitivity = sensitivity_analysis(
        forecast,
        optimized
    )

    fig = px.bar(
        sensitivity,
        x="assumption",
        y="uplift",
        color_discrete_sequence=["#a78bfa"]
    )

    st.plotly_chart(fig)

    show_table(
        sensitivity[
            [
                "assumption",
                "elasticity_multiplier",
                "occupancy",
                "revenue",
                "uplift",
                "uplift_pct"
            ]
        ]
    )

    download_report(
        comparison,
        "orion_scenario_comparison.csv"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ORION | Developed by Julia Fischer "
    "· Hospitality Technology Portfolio"
)

st.caption(
    "All hotel data is synthetic. Forecasts are "
    "validated on simulated historical data. "
    "Pricing recommendations use assumed elasticities "
    "and do not constitute verified commercial results."
)
