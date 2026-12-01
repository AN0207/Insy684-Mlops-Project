"""Hotel booking validation and chronological data splits used by the Prefect flow."""

from pathlib import Path

import pandas as pd


def load_bookings(path: Path) -> pd.DataFrame:
    bookings = pd.read_csv(path)
    if "is_canceled" not in bookings.columns:
        raise ValueError("Missing target column: is_canceled")
    return bookings


def validate_target(bookings: pd.DataFrame) -> None:
    target = bookings["is_canceled"]
    missing_count = int(target.isna().sum())
    observed_values = target.dropna().unique().tolist()

    # Report the labels before checking whether they are valid for training.
    print(f"Missing labels: {missing_count:,}")
    print(f"Observed label values: {observed_values}")

    if target.empty:
        raise ValueError("The booking dataset contains no rows.")
    if missing_count > 0:
        raise ValueError("Some bookings are missing the cancellation label.")
    if not target.isin([0, 1]).all():
        raise ValueError("Expected is_canceled to contain only 0 and 1.")

    # A value of 1 means the booking was canceled.
    print(f"Cancellation rate: {target.eq(1).mean():.2%}")


def prepare_bookings(bookings: pd.DataFrame):
    # Apply the same cleaning rules as the original notebook.
    data = bookings.drop_duplicates().copy()
    guests = data["adults"] + data["children"].fillna(0) + data["babies"]
    data = data.loc[(guests > 0) & ~(data["adr"] < 0)].copy()

    # Build arrival dates from the English month names in the CSV.
    months = (
        "January February March April May June July August "
        "September October November December"
    ).split()
    data["_arrival_date"] = pd.to_datetime({
        "year": data["arrival_date_year"],
        "month": data["arrival_date_month"].map(dict(zip(months, range(1, 13)))),
        "day": data["arrival_date_day_of_month"],
    })
    data = data.sort_values("_arrival_date", kind="stable").set_index("_arrival_date")

    # Keep the original cutoffs and preserve the order of same-day bookings.
    train = data.loc[:"2017-01-05"].reset_index(drop=True)
    valid = data.loc["2017-01-06":"2017-05-04"].reset_index(drop=True)
    test = data.loc["2017-05-05":].reset_index(drop=True)
    return train, valid, test
