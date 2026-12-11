
import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent / "orion.db"

connection = sqlite3.connect(DB_PATH)
connection.execute("PRAGMA foreign_keys = ON")

cursor = connection.cursor()


# ==========================================
# STAY DATES
# ==========================================

cursor.execute("""
CREATE TABLE IF NOT EXISTS stay_dates (
    stay_date TEXT PRIMARY KEY,
    capacity INTEGER NOT NULL DEFAULT 180,
    reference_rate REAL NOT NULL,
    is_event INTEGER NOT NULL DEFAULT 0,
    event_name TEXT,

    CHECK (capacity > 0),
    CHECK (reference_rate > 0),
    CHECK (is_event IN (0, 1))
)
""")


# ==========================================
# BOOKINGS
# ==========================================

cursor.execute("""
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stay_date TEXT NOT NULL,
    booking_date TEXT NOT NULL,
    nightly_rate REAL NOT NULL,
    channel TEXT NOT NULL,
    segment TEXT NOT NULL,
    cancellation_date TEXT,

    FOREIGN KEY (stay_date)
        REFERENCES stay_dates(stay_date),

    CHECK (nightly_rate > 0),
    CHECK (booking_date <= stay_date),
    CHECK (
        cancellation_date IS NULL OR
        (
            cancellation_date >= booking_date
            AND cancellation_date <= stay_date
        )
    )
)
""")


# ==========================================
# DATABASE INDEXES
# ==========================================

cursor.execute("""
CREATE INDEX IF NOT EXISTS idx_stay_date
ON bookings(stay_date)
""")

cursor.execute("""
CREATE INDEX IF NOT EXISTS idx_booking_date
ON bookings(booking_date)
""")

cursor.execute("""
CREATE INDEX IF NOT EXISTS idx_cancellation_date
ON bookings(cancellation_date)
""")


connection.commit()
connection.close()

print("ORION database initialized successfully.")
print(f"Database location: {DB_PATH}")
