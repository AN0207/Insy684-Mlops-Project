import os
from math import isclose
from pathlib import Path

import mlflow
from mlflow.models import infer_signature
from prefect import flow, task
from sklearn.metrics import roc_auc_score

import hotel_data
from hotel_models import BookingFeatureEngineer, cancellation_probability, fit_ensemble

DATA_PATH = Path(__file__).resolve().parent / "data" / "raw" / "hotel_bookings.csv"
load_bookings = task(hotel_data.load_bookings)
validate_target = task(hotel_data.validate_target)
prepare_bookings = task(hotel_data.prepare_bookings)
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

        # Compare the frozen members on the same held-out bookings.
        for name, member in (("extra-trees-v2", tree), ("mlp-v0", mlp)):
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params(member.named_steps["model"].get_params(deep=False))
                member_probabilities = member.predict_proba(inputs)[:, 1]
                mlflow.log_metric("test_roc_auc", roc_auc_score(test["is_canceled"], member_probabilities))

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
