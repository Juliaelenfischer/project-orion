
import numpy as np
import pandas as pd

from datetime import timedelta

from booking_pace import get_otb

from forecast import (
    AS_OF_DATE,
    TEST_DATE,
    load_data,
    generate_forecast
)


# ==========================================
# HISTORICAL RATE AND CANCELLATION ANALYSIS
# ==========================================

def prepare_history(daily, bookings, cutoff):

    history = bookings[
        bookings["stay_date"] < pd.Timestamp(cutoff)
    ].copy()

    history = history.merge(
        daily[["stay_date", "reference_rate"]],
        on="stay_date",
        how="left"
    )

    history["month"] = (
        history["stay_date"].dt.month
    )

    history["booking_lead"] = (
        history["stay_date"]
        - history["booking_date"]
    ).dt.days

    history["cancellation_lead"] = (
        history["stay_date"]
        - history["cancellation_date"]
    ).dt.days

    history["completed"] = (
        history["cancellation_date"].isna()
    )

    history["rate_ratio"] = (
        history["nightly_rate"]
        / history["reference_rate"]
    )

    return history


# ==========================================
# ESTIMATE BOOKING RETENTION
# ==========================================

def estimate_retention(history, month, lead):

    active = history[
        (history["booking_lead"] > lead)
        & (
            history["completed"]
            | (
                history["cancellation_lead"]
                <= lead
            )
        )
    ]

    seasonal = active[
        active["month"] == month
    ]

    if len(seasonal) >= 30:
        active = seasonal

    if active.empty:
        return 1.0

    return float(
        active["completed"].mean()
    )


# ==========================================
# ESTIMATE FUTURE BOOKING RATE
# ==========================================

def estimate_future_adr(
    history,
    month,
    lead,
    reference_rate
):

    future_bookings = history[
        history["completed"]
        & (history["booking_lead"] <= lead)
    ]

    seasonal = future_bookings[
        future_bookings["month"] == month
    ]

    if len(seasonal) >= 30:
        future_bookings = seasonal

    if future_bookings.empty:
        return float(reference_rate)

    ratio = future_bookings[
        "rate_ratio"
    ].mean()

    return float(reference_rate * ratio)


# ==========================================
# PROJECT ROOM REVENUE
# ==========================================

def project_revenue(
    demand,
    daily,
    bookings,
    cutoff
):

    history = prepare_history(
        daily,
        bookings,
        cutoff
    )

    start = demand["stay_date"].min().date()
    end = demand["stay_date"].max().date()

    otb = get_otb(
        cutoff,
        start,
        end
    )

    df = demand.merge(
        otb[["stay_date", "otb_revenue"]],
        on="stay_date",
        how="left",
        validate="one_to_one"
    )

    records = []

    for row in df.itertuples(index=False):

        retention = estimate_retention(
            history,
            row.month,
            row.lead_days
        )

        future_adr = estimate_future_adr(
            history,
            row.month,
            row.lead_days,
            row.reference_rate
        )

        expected_retained = min(
            row.otb_rooms * retention,
            row.forecast_rooms
        )

        expected_cancellations = (
            row.otb_rooms
            - expected_retained
        )

        expected_new_rooms = (
            row.forecast_rooms
            - expected_retained
        )

        if row.otb_rooms > 0:

            retained_revenue = (
                row.otb_revenue
                * expected_retained
                / row.otb_rooms
            )

        else:

            retained_revenue = 0.0

        cancellation_revenue_loss = (
            row.otb_revenue
            - retained_revenue
        )

        new_revenue = (
            expected_new_rooms
            * future_adr
        )

        forecast_revenue = (
            retained_revenue
            + new_revenue
        )

        forecast_adr = (
            forecast_revenue
            / row.forecast_rooms
            if row.forecast_rooms > 0
            else 0
        )

        forecast_revpar = (
            forecast_revenue
            / row.capacity
        )

        records.append({
            "retention_rate": retention,
            "expected_retained_rooms":
                expected_retained,
            "expected_cancelled_rooms":
                expected_cancellations,
            "expected_new_rooms":
                expected_new_rooms,
            "retained_revenue":
                retained_revenue,
            "cancellation_revenue_loss":
                cancellation_revenue_loss,
            "estimated_new_adr":
                future_adr,
            "expected_new_revenue":
                new_revenue,
            "forecast_revenue":
                forecast_revenue,
            "forecast_adr":
                forecast_adr,
            "forecast_revpar":
                forecast_revpar
        })

    result = pd.concat(
        [
            df.reset_index(drop=True),
            pd.DataFrame(records)
        ],
        axis=1
    )

    return result


# ==========================================
# REVENUE BACKTEST
# ==========================================

def evaluate_revenue(validation, bookings):

    completed = bookings[
        bookings["cancellation_date"].isna()
        & (
            bookings["stay_date"]
            < pd.Timestamp(AS_OF_DATE)
        )
    ]

    actual = (
        completed.groupby("stay_date")
        ["nightly_rate"]
        .sum()
        .rename("actual_revenue")
        .reset_index()
    )

    results = validation.merge(
        actual,
        on="stay_date",
        how="left"
    )

    results["actual_revenue"] = (
        results["actual_revenue"].fillna(0)
    )

    results["revenue_error"] = (
        results["forecast_revenue"]
        - results["actual_revenue"]
    )

    absolute_error = (
        results["revenue_error"].abs()
    )

    actual_total = (
        results["actual_revenue"].sum()
    )

    metrics = {
        "revenue_mae": absolute_error.mean(),
        "revenue_rmse": np.sqrt(
            (results["revenue_error"] ** 2).mean()
        ),
        "revenue_wape": (
            absolute_error.sum()
            / actual_total * 100
            if actual_total > 0
            else np.nan
        ),
        "revenue_bias": (
            results["revenue_error"].sum()
            / actual_total * 100
            if actual_total > 0
            else np.nan
        ),
        "actual_total": actual_total,
        "forecast_total":
            results["forecast_revenue"].sum()
    }

    return metrics, results


# ==========================================
# GENERATE REVENUE FORECAST
# ==========================================

def generate_revenue_forecast():

    demand, demand_metrics, validation = (
        generate_forecast()
    )

    daily, bookings = load_data()

    validation = project_revenue(
        validation,
        daily,
        bookings,
        TEST_DATE
    )

    revenue_metrics, validation = (
        evaluate_revenue(
            validation,
            bookings
        )
    )

    forecast = project_revenue(
        demand,
        daily,
        bookings,
        AS_OF_DATE
    )

    return (
        forecast,
        demand_metrics,
        revenue_metrics,
        validation
    )


# ==========================================
# VALIDATION AND OUTPUT
# ==========================================

if __name__ == "__main__":

    (
        forecast,
        demand_metrics,
        revenue_metrics,
        validation
    ) = generate_revenue_forecast()

    capacity = forecast["capacity"].sum()

    predicted_rooms = (
        forecast["forecast_rooms"].sum()
    )

    otb_revenue = (
        forecast["otb_revenue"].sum()
    )

    lost_revenue = (
        forecast[
            "cancellation_revenue_loss"
        ].sum()
    )

    new_revenue = (
        forecast[
            "expected_new_revenue"
        ].sum()
    )

    total_revenue = (
        forecast["forecast_revenue"].sum()
    )

    adr = (
        total_revenue / predicted_rooms
        if predicted_rooms else 0
    )

    revpar = total_revenue / capacity

    # Financial reconciliation.

    np.testing.assert_allclose(
        total_revenue,
        otb_revenue - lost_revenue + new_revenue
    )

    np.testing.assert_allclose(
        forecast["expected_retained_rooms"]
        + forecast["expected_new_rooms"],
        forecast["forecast_rooms"]
    )

    assert (
        forecast["forecast_revenue"] >= 0
    ).all()

    assert len(forecast) == 90

    print("=" * 50)
    print("ORION | REVENUE MODEL VALIDATION")
    print("=" * 50)

    print(
        f"Revenue MAE: EUR "
        f"{revenue_metrics['revenue_mae']:,.2f}"
    )

    print(
        f"Revenue RMSE: EUR "
        f"{revenue_metrics['revenue_rmse']:,.2f}"
    )

    print(
        f"Revenue WAPE: "
        f"{revenue_metrics['revenue_wape']:.2f}%"
    )

    print(
        f"Revenue bias: "
        f"{revenue_metrics['revenue_bias']:+.2f}%"
    )

    print(
        f"Historical actual revenue: EUR "
        f"{revenue_metrics['actual_total']:,.2f}"
    )

    print(
        f"Historical forecast revenue: EUR "
        f"{revenue_metrics['forecast_total']:,.2f}"
    )

    print()
    print("=" * 50)
    print("ORION | 90-DAY REVENUE FORECAST")
    print("=" * 50)

    print(f"As of: {AS_OF_DATE}")

    print(
        f"Forecast end: "
        f"{AS_OF_DATE + timedelta(days=89)}"
    )

    print(
        f"OTB revenue: EUR "
        f"{otb_revenue:,.2f}"
    )

    print(
        f"Expected cancellation loss: EUR "
        f"{lost_revenue:,.2f}"
    )

    print(
        f"Expected new booking revenue: EUR "
        f"{new_revenue:,.2f}"
    )

    print(
        f"Forecast room revenue: EUR "
        f"{total_revenue:,.2f}"
    )

    print(
        f"Expected net revenue pickup: EUR "
        f"{total_revenue - otb_revenue:+,.2f}"
    )

    print(
        f"Forecast occupancy: "
        f"{predicted_rooms / capacity * 100:.2f}%"
    )

    print(f"Forecast ADR: EUR {adr:.2f}")

    print(f"Forecast RevPAR: EUR {revpar:.2f}")

    print(
        f"Expected cancelled room nights: "
        f"{forecast['expected_cancelled_rooms'].sum():,.1f}"
    )

    print(
        f"Expected new room nights: "
        f"{forecast['expected_new_rooms'].sum():,.1f}"
    )

    print()
    print("ORION revenue forecast validation passed.")
