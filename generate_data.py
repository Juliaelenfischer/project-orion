
import sqlite3
import random

from datetime import date, timedelta
from pathlib import Path


# ==========================================
# SIMULATION CONFIGURATION
# ==========================================

DB_PATH = Path(__file__).resolve().parent / "orion.db"

START_DATE = date(2024, 1, 1)
AS_OF_DATE = date(2026, 12, 1)
END_DATE = AS_OF_DATE + timedelta(days=89)

CAPACITY = 180
MAX_LEAD_TIME = 180

rng = random.Random(42)


# ==========================================
# HOTEL SEASONALITY
# ==========================================

SEASONAL_OCCUPANCY = {
    1: 0.52,
    2: 0.56,
    3: 0.65,
    4: 0.73,
    5: 0.80,
    6: 0.88,
    7: 0.93,
    8: 0.95,
    9: 0.87,
    10: 0.76,
    11: 0.62,
    12: 0.58
}

SEASONAL_RATES = {
    1: 105,
    2: 110,
    3: 125,
    4: 140,
    5: 155,
    6: 175,
    7: 195,
    8: 210,
    9: 180,
    10: 155,
    11: 120,
    12: 135
}


# ==========================================
# SIMULATED SPECIAL EVENTS
# ==========================================

def get_event(day):

    if day.month == 6 and 10 <= day.day <= 13:
        return "Summer Festival"

    if day.month == 9 and 15 <= day.day <= 18:
        return "International Conference"

    if day.month == 11 and 10 <= day.day <= 14:
        return "Technology Summit"

    if day.month == 12 and 28 <= day.day <= 31:
        return "New Year Celebrations"

    return None


# ==========================================
# BOOKING LEAD TIME
# ==========================================

def generate_lead_time(segment):

    if segment == "Group":
        return rng.randint(30, MAX_LEAD_TIME)

    if segment == "Corporate":
        return rng.randint(0, 45)

    bucket = rng.choices(
        ["last_minute", "short", "medium", "long"],
        weights=[20, 35, 30, 15]
    )[0]

    ranges = {
        "last_minute": (0, 7),
        "short": (8, 30),
        "medium": (31, 90),
        "long": (91, MAX_LEAD_TIME)
    }

    return rng.randint(*ranges[bucket])


# ==========================================
# BOOKING GENERATION
# ==========================================

def create_booking(stay_date, reference_rate):

    segment = rng.choices(
        ["Leisure", "Corporate", "Group"],
        weights=[65, 25, 10]
    )[0]

    channel = rng.choices(
        ["Direct", "Booking.com", "Expedia", "Agency"],
        weights=[35, 40, 15, 10]
    )[0]

    lead_time = generate_lead_time(segment)

    booking_date = stay_date - timedelta(
        days=lead_time
    )

    segment_factor = {
        "Leisure": 1.00,
        "Corporate": 0.90,
        "Group": 0.82
    }[segment]

    lead_factor = (
        0.94 if lead_time > 90
        else 1.06 if lead_time <= 7
        else 1.00
    )

    nightly_rate = round(
        reference_rate
        * segment_factor
        * lead_factor
        * rng.uniform(0.90, 1.10),
        2
    )

    return (
        stay_date.isoformat(),
        booking_date.isoformat(),
        nightly_rate,
        channel,
        segment,
        None
    ), lead_time


# ==========================================
# CONNECT TO DATABASE
# ==========================================

if not DB_PATH.is_file():
    raise FileNotFoundError(
        "Run init_db.py before generating data."
    )

connection = sqlite3.connect(DB_PATH)
connection.execute("PRAGMA foreign_keys = ON")

cursor = connection.cursor()

existing_dates = cursor.execute(
    "SELECT COUNT(*) FROM stay_dates"
).fetchone()[0]

existing_bookings = cursor.execute(
    "SELECT COUNT(*) FROM bookings"
).fetchone()[0]

if existing_dates or existing_bookings:
    connection.close()

    print("Database already contains data.")
    print("Generation skipped to prevent duplicates.")

    raise SystemExit(0)


# ==========================================
# GENERATE HISTORICAL AND FUTURE DATA
# ==========================================

stay_dates = []
bookings = []

current_date = START_DATE

total_completed = 0
total_cancelled = 0
total_future = 0


while current_date <= END_DATE:

    month = current_date.month

    event_name = get_event(current_date)
    is_event = int(event_name is not None)

    is_weekend = current_date.weekday() in [4, 5]

    year_growth = (current_date.year - 2024) * 0.025

    expected_occupancy = (
        SEASONAL_OCCUPANCY[month]
        + year_growth
        + (0.06 if is_weekend else 0)
        + (0.12 if is_event else 0)
        + rng.gauss(0, 0.045)
    )

    expected_occupancy = max(
        0.25,
        min(1.00, expected_occupancy)
    )

    sold_rooms = round(
        CAPACITY * expected_occupancy
    )

    reference_rate = round(
        SEASONAL_RATES[month]
        * (1.10 if is_weekend else 1.00)
        * (1.25 if is_event else 1.00)
        * (1.03 ** (current_date.year - 2024)),
        2
    )

    stay_dates.append((
        current_date.isoformat(),
        CAPACITY,
        reference_rate,
        is_event,
        event_name
    ))

    # Track active bookings at each lead time
    # to prevent inventory from being exceeded.

    active_rooms = [0] * (MAX_LEAD_TIME + 1)

    # Generate bookings that will not cancel.

    for _ in range(sold_rooms):

        booking, lead_time = create_booking(
            current_date,
            reference_rate
        )

        bookings.append(booking)

        for lead in range(lead_time + 1):
            active_rooms[lead] += 1

        if current_date < AS_OF_DATE:
            total_completed += 1
        else:
            total_future += 1

    # Generate additional cancelled bookings.

    cancellation_attempts = round(
        sold_rooms * rng.uniform(0.10, 0.20)
    )

    for _ in range(cancellation_attempts):

        booking, lead_time = create_booking(
            current_date,
            reference_rate
        )

        if lead_time == 0:
            continue

        cancellation_lead = rng.randint(
            0, lead_time - 1
        )

        active_period = range(
            cancellation_lead + 1,
            lead_time + 1
        )

        if any(
            active_rooms[lead] >= CAPACITY
            for lead in active_period
        ):
            continue

        cancellation_date = (
            current_date
            - timedelta(days=cancellation_lead)
        )

        cancelled_booking = (
            *booking[:-1],
            cancellation_date.isoformat()
        )

        bookings.append(cancelled_booking)

        for lead in active_period:
            active_rooms[lead] += 1

        total_cancelled += 1

    current_date += timedelta(days=1)


# ==========================================
# INSERT DATA
# ==========================================

try:

    with connection:

        cursor.executemany("""
            INSERT INTO stay_dates (
                stay_date,
                capacity,
                reference_rate,
                is_event,
                event_name
            )
            VALUES (?, ?, ?, ?, ?)
        """, stay_dates)

        cursor.executemany("""
            INSERT INTO bookings (
                stay_date,
                booking_date,
                nightly_rate,
                channel,
                segment,
                cancellation_date
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, bookings)

finally:

    connection.close()


# ==========================================
# GENERATION SUMMARY
# ==========================================

print("=" * 50)
print("ORION | DATA GENERATION")
print("=" * 50)

print(f"Historical start: {START_DATE}")
print(f"Simulation reference: {AS_OF_DATE}")
print(f"Forecast end: {END_DATE}")

print(f"Hotel capacity: {CAPACITY}")
print(f"Stay dates: {len(stay_dates):,}")
print(f"Total booking records: {len(bookings):,}")
print(f"Historical room nights: {total_completed:,}")
print(f"Future simulated room nights: {total_future:,}")
print(f"Cancelled room nights: {total_cancelled:,}")

print("=" * 50)
print("ORION data generated successfully.")
