
import sqlite3
import pandas as pd

from pathlib import Path
from datetime import date, timedelta


DB_PATH = Path(__file__).resolve().parent / "orion.db"

AS_OF_DATE = date(2026, 12, 1)


# ==========================================
# ON THE BOOKS
# ==========================================

def get_otb(snapshot_date, start_date, end_date):

    query = """
    SELECT
        s.stay_date,
        s.capacity,
        COUNT(b.id) AS otb_rooms,
        COALESCE(SUM(b.nightly_rate), 0) AS otb_revenue

    FROM stay_dates AS s

    LEFT JOIN bookings AS b
        ON s.stay_date = b.stay_date

        AND b.booking_date < ?

        AND (
            b.cancellation_date IS NULL
            OR b.cancellation_date >= ?
        )

    WHERE s.stay_date BETWEEN ? AND ?

    GROUP BY s.stay_date, s.capacity

    ORDER BY s.stay_date
    """

    with sqlite3.connect(DB_PATH) as connection:

        df = pd.read_sql_query(
            query,
            connection,
            params=(
                snapshot_date.isoformat(),
                snapshot_date.isoformat(),
                start_date.isoformat(),
                end_date.isoformat()
            )
        )

    df["stay_date"] = pd.to_datetime(
        df["stay_date"]
    )

    df["otb_occupancy"] = (
        df["otb_rooms"] / df["capacity"] * 100
    )

    df["otb_adr"] = (
        df["otb_revenue"]
        / df["otb_rooms"].replace(0, float("nan"))
    ).fillna(0)

    df["otb_revpar"] = (
        df["otb_revenue"] / df["capacity"]
    )

    return df


# ==========================================
# PICKUP ANALYSIS
# ==========================================

def get_pickup(
    snapshot_date,
    start_date,
    end_date,
    pickup_days=7
):

    previous_date = (
        snapshot_date
        - timedelta(days=pickup_days)
    )

    current = get_otb(
        snapshot_date,
        start_date,
        end_date
    )

    previous = get_otb(
        previous_date,
        start_date,
        end_date
    )

    previous = previous[
        [
            "stay_date",
            "otb_rooms",
            "otb_revenue"
        ]
    ].rename(columns={
        "otb_rooms": "previous_otb_rooms",
        "otb_revenue": "previous_otb_revenue"
    })

    df = current.merge(
        previous,
        on="stay_date",
        how="left"
    )

    df["pickup_rooms"] = (
        df["otb_rooms"]
        - df["previous_otb_rooms"]
    )

    df["pickup_revenue"] = (
        df["otb_revenue"]
        - df["previous_otb_revenue"]
    )

    return df


# ==========================================
# BOOKING PACE
# ==========================================

def get_booking_pace(
    stay_date,
    as_of_date=AS_OF_DATE,
    max_lead_time=180
):

    records = []

    for lead_days in range(max_lead_time, -1, -1):

        snapshot_date = (
            stay_date
            - timedelta(days=lead_days)
        )

        if snapshot_date > as_of_date:
            continue

        otb = get_otb(
            snapshot_date,
            stay_date,
            stay_date
        )

        if otb.empty:
            continue

        row = otb.iloc[0]

        records.append({
            "snapshot_date": snapshot_date,
            "stay_date": stay_date,
            "lead_days": lead_days,
            "otb_rooms": int(row["otb_rooms"]),
            "otb_revenue": row["otb_revenue"],
            "otb_occupancy": row["otb_occupancy"]
        })

    return pd.DataFrame(records)


# ==========================================
# SAME TIME LAST YEAR
# ==========================================

def compare_booking_pace(stay_date):

    previous_year = (
        pd.Timestamp(stay_date)
        - pd.DateOffset(years=1)
    ).date()

    current = get_booking_pace(stay_date)

    previous = get_booking_pace(previous_year)

    previous = previous[
        [
            "lead_days",
            "otb_rooms",
            "otb_revenue"
        ]
    ].rename(columns={
        "otb_rooms": "stly_rooms",
        "otb_revenue": "stly_revenue"
    })

    df = current.merge(
        previous,
        on="lead_days",
        how="left"
    )

    df["rooms_variance"] = (
        df["otb_rooms"] - df["stly_rooms"]
    )

    df["rooms_variance_pct"] = (
        df["rooms_variance"]
        / df["stly_rooms"].replace(
            0, float("nan")
        )
        * 100
    )

    return df


# ==========================================
# VALIDATION
# ==========================================

if __name__ == "__main__":

    start_date = AS_OF_DATE

    end_date = (
        AS_OF_DATE
        + timedelta(days=89)
    )

    otb = get_otb(
        AS_OF_DATE,
        start_date,
        end_date
    )

    pickup = get_pickup(
        AS_OF_DATE,
        start_date,
        end_date,
        pickup_days=7
    )

    available_rooms = otb["capacity"].sum()

    booked_rooms = otb["otb_rooms"].sum()

    revenue = otb["otb_revenue"].sum()

    occupancy = (
        booked_rooms / available_rooms * 100
    )

    adr = (
        revenue / booked_rooms
        if booked_rooms else 0
    )

    revpar = revenue / available_rooms

    assert len(otb) == 90

    assert (
        otb["otb_rooms"] <= otb["capacity"]
    ).all()

    assert (otb["otb_rooms"] >= 0).all()

    print("=" * 50)
    print("ORION | ON THE BOOKS")
    print("=" * 50)

    print(f"As of: {AS_OF_DATE}")
    print(f"Forecast start: {start_date}")
    print(f"Forecast end: {end_date}")

    print(f"Available room nights: {available_rooms:,}")
    print(f"Booked room nights: {booked_rooms:,}")
    print(f"OTB occupancy: {occupancy:.2f}%")
    print(f"OTB revenue: EUR {revenue:,.2f}")
    print(f"OTB ADR: EUR {adr:.2f}")
    print(f"OTB RevPAR: EUR {revpar:.2f}")

    print()
    print("=" * 50)
    print("ORION | 7-DAY NET PICKUP")
    print("=" * 50)

    print(
        f"Room nights pickup: "
        f"{pickup['pickup_rooms'].sum():+,}"
    )

    print(
        f"Revenue pickup: EUR "
        f"{pickup['pickup_revenue'].sum():+,.2f}"
    )

    print()
    print("=" * 50)
    print("ORION | BOOKING PACE VS STLY")
    print("=" * 50)

    target_date = date(2026, 12, 31)

    pace = compare_booking_pace(target_date)

    print(f"Target stay date: {target_date}")

    columns = [
        "lead_days",
        "otb_rooms",
        "stly_rooms",
        "rooms_variance",
        "rooms_variance_pct"
    ]

    print(
        pace[columns].tail(10)
        .round(2)
        .to_string(index=False)
    )

    print()
    print("ORION booking pace validation passed.")

