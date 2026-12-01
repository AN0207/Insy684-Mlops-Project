from pathlib import Path

import pandas as pd
from prefect import flow, task

# Locate the raw booking data relative to this script.
DATA_PATH = Path(__file__).resolve().parent / "data" / "raw" / "hotel_bookings.csv"


@task
def load_bookings(path: Path) -> pd.DataFrame:
    bookings = pd.read_csv(path)
    if "is_canceled" not in bookings.columns:
        raise ValueError("Missing target column: is_canceled")
    return bookings


@flow(name="hotel-cancellation-training", log_prints=True)
def hotel_training_flow():
    bookings = load_bookings(DATA_PATH)
    print(f"Loaded {len(bookings):,} bookings.")
    print("Target column found: is_canceled")


if __name__ == "__main__":
    hotel_training_flow()