"""Unseen hotel bookings for traffic simulation and drift monitoring.

The model was tested on bookings arriving from 2017-05-05 onward. We split that
held-out period in two with a fixed seed:

* the reference half is what Evidently compares live traffic against;
* the traffic half is what the simulator sends to the API.

Both halves come from the same period, so normal traffic shows no drift. Drift
mode resamples the traffic half and shifts its inputs on purpose.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hotel_data import load_bookings, prepare_bookings

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "hotel_bookings.csv"
TARGET = "is_canceled"

# The 22 fields accepted by POST /predict, in the documented order.
FEATURES = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "meal", "country", "market_segment",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "reserved_room_type", "deposit_type", "agent", "company", "customer_type", "adr",
]
INTEGER_FIELDS = [
    "lead_time", "arrival_date_year", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
]
FLOAT_FIELDS = ["children", "agent", "company", "adr"]

# How Evidently should treat each field. Agent and company are IDs, so their
# distance as numbers means nothing; we compare them as categories.
NUMERIC_FEATURES = [
    "lead_time", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "previous_cancellations", "previous_bookings_not_canceled", "adr",
]
CATEGORICAL_FEATURES = [f for f in FEATURES if f not in NUMERIC_FEATURES]

MONTHS = (
    "January February March April May June July August "
    "September October November December"
).split()
DAYS_IN_MONTH = dict(zip(MONTHS, [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))


def load_unseen_pools(path: Path = DATA_PATH, seed: int = 684):
    """Return (reference, traffic) halves of the held-out test period."""
    _, _, test = prepare_bookings(load_bookings(path))
    test = test[FEATURES + [TARGET]].reset_index(drop=True)
    order = np.random.default_rng(seed).permutation(len(test))
    half = len(test) // 2
    reference = test.iloc[order[:half]].reset_index(drop=True)
    traffic = test.iloc[order[half:]].reset_index(drop=True)
    return reference, traffic


def to_request(row: pd.Series) -> dict:
    """Convert one booking row into the JSON body that POST /predict expects."""
    body = {}
    for field in FEATURES:
        value = row[field]
        if pd.isna(value):
            body[field] = None
        elif field in INTEGER_FIELDS:
            body[field] = int(value)
        elif field in FLOAT_FIELDS:
            body[field] = float(value)
        else:
            body[field] = str(value)
    return body


def sample_normal(pool: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """A typical unseen booking, drawn uniformly from the traffic half."""
    return pool.iloc[int(rng.integers(len(pool)))]


def drift_weights(pool: pd.DataFrame) -> np.ndarray:
    """Sampling weights for the drift scenario.

    Scenario: an online-travel-agency campaign brings far more long-lead,
    non-refundable City Hotel bookings than the model is used to.
    """
    weights = np.ones(len(pool))
    weights *= np.where(pool["hotel"].eq("City Hotel"), 3.0, 1.0)
    weights *= np.where(pool["market_segment"].isin(["Online TA", "Groups"]), 3.0, 1.0)
    weights *= np.where(pool["deposit_type"].eq("Non Refund"), 4.0, 1.0)
    weights *= np.where(pool["lead_time"].gt(120), 3.0, 1.0)
    return weights / weights.sum()


def sample_drifted(
    pool: pd.DataFrame, rng: np.random.Generator, weights: np.ndarray | None = None
) -> pd.Series:
    """A booking from the drift scenario: biased resampling plus shifted inputs.

    The known outcome stays the real one from the dataset, so the monitor can
    still score the model honestly against it.
    """
    if weights is None:
        weights = drift_weights(pool)
    row = pool.iloc[int(rng.choice(len(pool), p=weights))].copy()
    row["lead_time"] = int(round(row["lead_time"] * 1.8 + 30))
    row["adr"] = round(float(row["adr"]) * 1.35 + 15, 2)
    row["stays_in_week_nights"] = int(row["stays_in_week_nights"]) + int(rng.integers(0, 3))
    if rng.random() < 0.5:
        row["country"] = str(rng.choice(["CHN", "USA", "BRA", "IND", "KOR"]))
    if rng.random() < 0.6:  # Campaign packages are sold to couples and small groups.
        row["adults"] = int(rng.choice([2, 3]))
    if rng.random() < 0.4:  # Room-only rates from the travel agency.
        row["meal"] = "SC"
    if rng.random() < 0.5:
        row["customer_type"] = "Transient-Party"
    return row


def invalid_request(row: pd.Series, rng: np.random.Generator) -> dict:
    """A broken booking, like a client sending bad input. The API returns 422."""
    body = to_request(row)
    if rng.random() < 0.5:
        # A date that does not exist, e.g. 31 April or 30 February.
        month = str(rng.choice([m for m in MONTHS if DAYS_IN_MONTH[m] < 31]))
        body["arrival_date_month"] = month
        body["arrival_date_day_of_month"] = 31 if month != "February" else 30
    else:
        body.update(adults=0, children=0.0, babies=0)  # A booking with no guests.
    return body
