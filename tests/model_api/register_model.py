import json
import os
from pathlib import Path

import mlflow
from mlflow.models import infer_signature

from hotel_data import load_bookings, prepare_bookings
from hotel_models import BookingFeatureEngineer, cancellation_probability, fit_ensemble


def register_fixture(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{directory / 'mlflow.db'}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = mlflow.create_experiment(
        "hotel-api-integration",
        artifact_location=None
        if tracking_uri.startswith("http")
        else str(directory / "artifacts"),
    )
    bookings = load_bookings(Path("data/raw/hotel_bookings.csv"))
    train, valid, test = prepare_bookings(bookings)
    tree, mlp = fit_ensemble(train, valid)
    excluded = BookingFeatureEngineer.LEAKY_OR_POST_BOOKING + [
        "is_canceled",
        "distribution_channel",
        "arrival_date_week_number",
    ]
    inputs = test.drop(columns=excluded)

    def predict_booking(model_input):
        return cancellation_probability(tree, mlp, model_input)

    with mlflow.start_run(experiment_id=experiment_id):
        probabilities = predict_booking(inputs)
        saved = mlflow.pyfunc.log_model(
            name="booking-ensemble",
            python_model=predict_booking,
            code_paths=[str(Path("hotel_models.py").resolve())],
            signature=infer_signature(inputs, probabilities),
            input_example=inputs.iloc[:1],
            registered_model_name="hotel-cancellation",
        )
    sample = {
        "booking": json.loads(inputs.iloc[:1].to_json(orient="records"))[0],
        "expected_probability": float(probabilities[0]),
        "true_label": int(test.iloc[0]["is_canceled"]),
        "model_version": str(saved.registered_model_version),
    }
    (directory / "sample.json").write_text(json.dumps(sample))
    return sample


if __name__ == "__main__":
    directory = Path(os.environ.get("FIXTURE_DIR", "/fixture"))
    if not (directory / "sample.json").exists():
        register_fixture(directory)
