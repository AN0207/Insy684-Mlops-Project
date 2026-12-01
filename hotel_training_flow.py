import os
from math import isclose

import mlflow
from mlflow.models import infer_signature
from hotel_models import BookingFeatureEngineer

from pathlib import Path

import pandas as pd
from prefect import flow, task
from sklearn.metrics import roc_auc_score

from hotel_models import cancellation_probability, fit_ensemble

# Locate the raw booking data relative to this script.
DATA_PATH = Path(__file__).resolve().parent / "data" / "raw" / "hotel_bookings.csv"


@task
def load_bookings(path: Path) -> pd.DataFrame:
    bookings = pd.read_csv(path)
    if "is_canceled" not in bookings.columns:
        raise ValueError("Missing target column: is_canceled")
    return bookings


@task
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


@task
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


train_ensemble = task(fit_ensemble, name="train-hotel-ensemble", persist_result=False)


@flow(name="hotel-cancellation-training", log_prints=True)
def hotel_training_flow():
    bookings = load_bookings(DATA_PATH)
    validate_target(bookings)
    train, valid, test = prepare_bookings(bookings)

    # Use the local MLflow server unless Docker supplies another address.
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("Hotel-Cancellation-Prediction")

    with mlflow.start_run(run_name="prefect-extra-trees-mlp") as run:
        tree, mlp = train_ensemble(train, valid)
        mlflow.log_params({
            "ensemble": "Extra Trees V2 + MLP V0",
            "tree_weight": 0.5,
            "mlp_weight": 0.5,
            "tree_max_depth": tree.named_steps["model"].max_depth,
            "mlp_alpha": mlp.named_steps["model"].alpha,
            "training_rows": len(train) + len(valid),
        })

        # Accept the same booking-time fields that the API will receive.
        excluded = BookingFeatureEngineer.LEAKY_OR_POST_BOOKING + [
            "is_canceled", "distribution_channel", "arrival_date_week_number",
        ]
        inputs = test.drop(columns=excluded)
        sample = inputs.iloc[:1]

        def predict_booking(model_input):
            return cancellation_probability(tree, mlp, model_input)

        probabilities = predict_booking(inputs)
        auc = roc_auc_score(test["is_canceled"], probabilities)
        mlflow.log_metric("test_roc_auc", auc)

        # Register both fitted pipelines and their shared feature-engineering code.
        saved = mlflow.pyfunc.log_model(
            name="booking-ensemble",
            python_model=predict_booking,
            code_paths=[str(Path(__file__).with_name("hotel_models.py").resolve())],
            signature=infer_signature(inputs, probabilities),
            input_example=sample,
            registered_model_name="hotel-cancellation",
        )

        # Reload this exact version and verify the first booking.
        uri = f"models:/hotel-cancellation/{saved.registered_model_version}"
        loaded = mlflow.pyfunc.load_model(uri)
        result = float(loaded.predict(sample)[0])
        if not isclose(result, float(probabilities[0]), abs_tol=1e-8):
            raise ValueError("Registered model prediction differs from the training flow.")

        print(f"MLflow run ID: {run.info.run_id}")
        print(f"Verified registered model: {uri}")
        print(f"Sample probability: {result:.8f} | Test ROC AUC: {auc:.4f}")


if __name__ == "__main__":
    hotel_training_flow()
