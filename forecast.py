
import sqlite3

import numpy as np
import pandas as pd

from pathlib import Path
from datetime import date, timedelta

from demand_model import DemandRegressor
from demand_model import mean_absolute_error
from demand_model import mean_squared_error

from booking_pace import get_pickup


# ==========================================
# CONFIGURATION
# ==========================================

DB_PATH = Path(__file__).resolve().parent / "orion.db"

AS_OF_DATE = date(2026, 12, 1)
TEST_DATE = date(2026, 9, 1)

FORECAST_DAYS = 90
MAX_LEAD_TIME = 180

FEATURES = [
    "month",
    "day_of_week",
    "is_weekend",
    "is_event",
    "capacity",
    "reference_rate",
    "lead_days",
    "otb_rooms",
    "pickup_7d"
]


# ==========================================
# LOAD DATABASE
# ==========================================

def load_data():

    with sqlite3.connect(DB_PATH) as connection:

        daily = pd.read_sql_query("""
            SELECT *
            FROM stay_dates
            ORDER BY stay_date
        """, connection)

        bookings = pd.read_sql_query("""
            SELECT *
            FROM bookings
        """, connection)

    daily["stay_date"] = pd.to_datetime(
        daily["stay_date"]
    )

    for column in [
        "stay_date",
        "booking_date",
        "cancellation_date"
    ]:

        bookings[column] = pd.to_datetime(
            bookings[column]
        )

    return daily, bookings


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def build_features():

    daily, bookings = load_data()

    date_index = pd.Index(daily["stay_date"])

    rows = date_index.get_indexer(
        bookings["stay_date"]
    )

    booking_lead = (
        bookings["stay_date"]
        - bookings["booking_date"]
    ).dt.days.to_numpy(dtype=int)

    shape = (
        len(daily),
        MAX_LEAD_TIME + 2
    )

    booked = np.zeros(shape, dtype=int)
    cancelled = np.zeros(shape, dtype=int)

    np.add.at(
        booked,
        (rows, booking_lead),
        1
    )

    cancellation_mask = (
        bookings["cancellation_date"].notna()
    )

    cancellation_lead = (
        bookings.loc[cancellation_mask, "stay_date"]
        - bookings.loc[
            cancellation_mask,
            "cancellation_date"
        ]
    ).dt.days.to_numpy(dtype=int)

    np.add.at(
        cancelled,
        (
            rows[cancellation_mask.to_numpy()],
            cancellation_lead
        ),
        1
    )

    # Reconstruct start-of-day booking snapshots.

    net_bookings = booked - cancelled

    cumulative = np.cumsum(
        net_bookings[:, ::-1],
        axis=1
    )[:, ::-1]

    # Exclude reservations and cancellations
    # occurring on the snapshot date itself.

    otb = cumulative[:, 1:]

    horizons = np.arange(FORECAST_DAYS)

    features = daily.loc[
        daily.index.repeat(FORECAST_DAYS)
    ].reset_index(drop=True)

    features["lead_days"] = np.tile(
        horizons,
        len(daily)
    )

    features["otb_rooms"] = (
        otb[:, horizons].reshape(-1)
    )

    features["pickup_7d"] = (
        otb[:, horizons]
        - otb[:, horizons + 7]
    ).reshape(-1)

    features["month"] = (
        features["stay_date"].dt.month
    )

    features["day_of_week"] = (
        features["stay_date"].dt.dayofweek
    )

    features["is_weekend"] = (
        features["day_of_week"].isin([4, 5])
    ).astype(int)

    features["snapshot_date"] = (
        features["stay_date"]
        - pd.to_timedelta(
            features["lead_days"],
            unit="D"
        )
    )

    # Final occupied room nights.
    # Kept separate from prediction features.

    completed = bookings[
        bookings["cancellation_date"].isna()
    ]

    actual = (
        completed.groupby("stay_date")
        .size()
        .reindex(date_index, fill_value=0)
        .rename("actual_rooms")
        .reset_index()
    )

    actual.columns = [
        "stay_date",
        "actual_rooms"
    ]

    return features, actual


# ==========================================
# MODEL TRAINING
# ==========================================

def train_model(features, actual, cutoff_date):

    cutoff = pd.Timestamp(cutoff_date)

    # Only use stay dates completed
    # before the training cutoff.

    historical = features[
        features["stay_date"] < cutoff
    ]

    training = historical.merge(
        actual[actual["stay_date"] < cutoff],
        on="stay_date",
        how="inner"
    )

    X = training[FEATURES]
    y = training["actual_rooms"]

    model = DemandRegressor(alpha=10.0)

    model.fit(X, y)

    return model


# ==========================================
# GENERATE FORECAST
# ==========================================

def predict_period(
    model,
    features,
    as_of_date,
    days=FORECAST_DAYS
):

    start = pd.Timestamp(as_of_date)

    end = start + pd.Timedelta(
        days=days - 1
    )

    forecast = features[
        (features["snapshot_date"] == start)
        & (features["stay_date"] >= start)
        & (features["stay_date"] <= end)
    ].copy()

    forecast = forecast.sort_values(
        "stay_date"
    ).reset_index(drop=True)

    predictions = model.predict(
        forecast[FEATURES]
    )

    forecast["forecast_rooms"] = np.rint(
        np.clip(
            predictions,
            0,
            forecast["capacity"].to_numpy()
        )
    ).astype(int)

    forecast["forecast_occupancy"] = (
        forecast["forecast_rooms"]
        / forecast["capacity"]
        * 100
    )

    forecast["remaining_inventory"] = (
        forecast["capacity"]
        - forecast["forecast_rooms"]
    )

    forecast["expected_net_pickup"] = (
        forecast["forecast_rooms"]
        - forecast["otb_rooms"]
    )

    return forecast


# ==========================================
# HISTORICAL BACKTEST
# ==========================================

def evaluate_model(features, actual):

    model = train_model(
        features,
        actual,
        TEST_DATE
    )

    predictions = predict_period(
        model,
        features,
        TEST_DATE
    )

    results = predictions.merge(
        actual[
            actual["stay_date"]
            < pd.Timestamp(AS_OF_DATE)
        ],
        on="stay_date",
        how="inner"
    )

    actual_rooms = results["actual_rooms"]
    predicted_rooms = results["forecast_rooms"]

    mae = mean_absolute_error(
        actual_rooms,
        predicted_rooms
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_rooms,
            predicted_rooms
        )
    )

    # Compare against a simple baseline:
    # assume final occupancy equals current OTB.

    baseline_mae = mean_absolute_error(
        actual_rooms,
        results["otb_rooms"]
    )

    # Seasonal baseline:
    # same calendar date last year.

    actual_by_date = actual.set_index(
        "stay_date"
    )["actual_rooms"]

    previous_dates = (
        results["stay_date"]
        - pd.DateOffset(years=1)
    )

    seasonal_prediction = previous_dates.map(
        actual_by_date
    )

    seasonal_mae = mean_absolute_error(
        actual_rooms,
        seasonal_prediction
    )

    occupancy_error = (
        (
            actual_rooms - predicted_rooms
        ).abs()
        / results["capacity"]
        * 100
    ).mean()

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "baseline_mae": baseline_mae,
        "seasonal_mae": seasonal_mae,
        "occupancy_error": occupancy_error,
        "test_days": len(results)
    }

    return metrics, results


# ==========================================
# FINAL FORECAST
# ==========================================

def generate_forecast():

    features, actual = build_features()

    metrics, validation = evaluate_model(
        features,
        actual
    )

    final_model = train_model(
        features,
        actual,
        AS_OF_DATE
    )

    forecast = predict_period(
        final_model,
        features,
        AS_OF_DATE
    )

    return forecast, metrics, validation


# ==========================================
# VALIDATION AND OUTPUT
# ==========================================

if __name__ == "__main__":

    forecast, metrics, validation = (
        generate_forecast()
    )

    end_date = (
        AS_OF_DATE + timedelta(days=89)
    )

    reference = get_pickup(
        AS_OF_DATE,
        AS_OF_DATE,
        end_date,
        pickup_days=7
    )

    # Cross-check against booking_pace.py.

    np.testing.assert_array_equal(
        forecast["otb_rooms"],
        reference["otb_rooms"]
    )

    np.testing.assert_array_equal(
        forecast["pickup_7d"],
        reference["pickup_rooms"]
    )

    assert len(forecast) == 90

    assert (
        forecast["forecast_rooms"]
        <= forecast["capacity"]
    ).all()

    assert (
        forecast["forecast_rooms"] >= 0
    ).all()

    assert metrics["test_days"] == 90

    print("=" * 50)
    print("ORION | MODEL VALIDATION")
    print("=" * 50)

    print(
        f"Test days: "
        f"{metrics['test_days']}"
    )

    print(
        f"MAE: "
        f"{metrics['mae']:.2f} rooms"
    )

    print(
        f"RMSE: "
        f"{metrics['rmse']:.2f} rooms"
    )

    print(
        f"OTB baseline MAE: "
        f"{metrics['baseline_mae']:.2f} rooms"
    )

    print(
        f"Seasonal baseline MAE: "
        f"{metrics['seasonal_mae']:.2f} rooms"
    )

    print(
        f"Occupancy error: "
        f"{metrics['occupancy_error']:.2f} pp"
    )

    print()
    print("=" * 50)
    print("ORION | 90-DAY DEMAND FORECAST")
    print("=" * 50)

    capacity = forecast["capacity"].sum()

    booked = forecast["otb_rooms"].sum()

    predicted = forecast["forecast_rooms"].sum()

    occupancy = predicted / capacity * 100

    print(f"As of: {AS_OF_DATE}")
    print(f"Forecast end: {end_date}")

    print(f"Available room nights: {capacity:,}")
    print(f"OTB room nights: {booked:,}")
    print(f"Forecast room nights: {predicted:,}")

    print(
        f"Forecast occupancy: "
        f"{occupancy:.2f}%"
    )

    print(
        f"Expected net pickup: "
        f"{predicted - booked:+,}"
    )

    print()
    print("FIRST 10 FORECAST DAYS")

    columns = [
        "stay_date",
        "otb_rooms",
        "forecast_rooms",
        "forecast_occupancy"
    ]

    print(
        forecast[columns]
        .head(10)
        .round(2)
        .to_string(index=False)
    )

    print()
    print("ORION forecast validation passed.")
