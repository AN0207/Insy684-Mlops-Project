"""Drift monitor: score recent predictions with Evidently and save the results.

Every MONITOR_INTERVAL_SECONDS, the monitor reads the latest WINDOW_SIZE rows of
hotel_prediction_logs and runs two Evidently reports:

1. Data drift: the 22 booking inputs against the reference half of the
   held-out test period (see monitoring/data.py). Numeric features use the
   normed Wasserstein distance and categorical features the Jensen-Shannon
   distance; a feature drifts when its distance exceeds DRIFT_THRESHOLD (0.1),
   and the dataset drifts when at least DATASET_DRIFT_SHARE (30%) of features do.
   Categories rarer than 1% of the reference are grouped as "other".
2. Model performance: ROC AUC, accuracy, precision, recall and F1 on the rows
   in the window whose true outcome is known, using the API's 0.45 rule.

Results go to hotel_drift_reports, hotel_feature_drift and
hotel_performance_reports, which Grafana reads and alerts on.
"""

import logging
import os
import time
import warnings

import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import Accuracy, F1Score, Precision, Recall, RocAuc
from evidently.presets import DataDriftPreset
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from monitoring.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, load_unseen_pools
from monitoring.storage import DriftReport, FeatureDrift, PerformanceReport, engine_from_env

logger = logging.getLogger("drift-monitor")
FOLLOW_UP_THRESHOLD = 0.45  # Same rule as the API: flag when probability > 0.45.
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.1"))
# The whole booking mix counts as drifted when at least 30% of features drift.
# Normal traffic stays near 0-5%; the drift scenario reaches about 45%.
DATASET_DRIFT_SHARE = float(os.getenv("DATASET_DRIFT_SHARE", "0.3"))

RECENT_PREDICTIONS = text(
    """
    SELECT created_at, booking, cancellation_probability, flag_for_follow_up, true_label
    FROM hotel_prediction_logs
    ORDER BY created_at DESC
    LIMIT :limit
    """
)


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Give reference and live bookings identical column types for Evidently."""
    features = frame[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce").astype("float64")
    for column in CATEGORICAL_FEATURES:
        values = features[column]
        if column in ("agent", "company", "is_repeated_guest"):
            values = pd.to_numeric(values, errors="coerce").map(
                lambda v: "none" if pd.isna(v) else str(int(v))
            )
        features[column] = values.fillna("none").astype(str)
    return features


def group_rare_categories(
    reference: pd.DataFrame, current: pd.DataFrame, min_share: float = 0.01
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge categories rarer than 1% of the reference into "other".

    Country and agent have hundreds of rare values. Without grouping, a window
    of a few hundred bookings looks "drifted" by chance alone.
    """
    reference, current = reference.copy(), current.copy()
    for column in CATEGORICAL_FEATURES:
        shares = reference[column].value_counts(normalize=True)
        common = shares[shares >= min_share].index
        reference[column] = reference[column].where(reference[column].isin(common), "other")
        current[column] = current[column].where(current[column].isin(common), "other")
    return reference, current


def _definition() -> DataDefinition:
    return DataDefinition(
        numerical_columns=NUMERIC_FEATURES, categorical_columns=CATEGORICAL_FEATURES
    )


def measure_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Run Evidently's data drift preset and return a summary plus per-feature scores."""
    report = Report(
        [
            DataDriftPreset(
                num_method="wasserstein",
                cat_method="jensenshannon",
                threshold=DRIFT_THRESHOLD,
                drift_share=DATASET_DRIFT_SHARE,
            )
        ]
    )
    reference, current = group_rare_categories(
        prepare_features(reference), prepare_features(current)
    )
    snapshot = report.run(
        Dataset.from_pandas(current, data_definition=_definition()),
        Dataset.from_pandas(reference, data_definition=_definition()),
    )
    features = []
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config["type"].endswith("ValueDrift"):
            score = float(metric["value"])
            threshold = float(config["threshold"])
            features.append(
                {
                    "feature": config["column"],
                    "method": config["method"],
                    "score": score,
                    "threshold": threshold,
                    # Evidently's rule for distance methods: drift when above threshold.
                    "drifted": score > threshold,
                }
            )
    drifted = sum(f["drifted"] for f in features)
    total = len(features)
    share = drifted / total if total else 0.0
    return {
        "drifted_features": drifted,
        "total_features": total,
        "share_drifted": share,
        "dataset_drift": share >= DATASET_DRIFT_SHARE,
        "features": sorted(features, key=lambda f: f["score"], reverse=True),
    }


def measure_performance(labels, probabilities) -> dict | None:
    """Run Evidently classification metrics on predictions with known outcomes."""
    frame = pd.DataFrame(
        {"target": np.asarray(labels, dtype=int), "probability": np.asarray(probabilities, dtype=float)}
    )
    if frame.empty:
        return None
    definition = DataDefinition(
        numerical_columns=["probability"],
        classification=[
            BinaryClassification(target="target", prediction_probas="probability", pos_label=1)
        ],
    )
    metrics = {
        "accuracy": Accuracy(probas_threshold=FOLLOW_UP_THRESHOLD),
        "precision": Precision(probas_threshold=FOLLOW_UP_THRESHOLD),
        "recall": Recall(probas_threshold=FOLLOW_UP_THRESHOLD),
        "f1": F1Score(probas_threshold=FOLLOW_UP_THRESHOLD),
    }
    both_classes = frame["target"].nunique() == 2
    if both_classes:  # ROC AUC needs canceled and kept bookings in the window.
        metrics["roc_auc"] = RocAuc(probas_threshold=FOLLOW_UP_THRESHOLD)
    snapshot = Report(list(metrics.values())).run(
        Dataset.from_pandas(frame, data_definition=definition), None
    )
    values = [float(m["value"]) for m in snapshot.dict()["metrics"]]
    result = dict(zip(metrics, values))
    result.setdefault("roc_auc", None)
    result.update(
        labeled_rows=len(frame),
        actual_cancel_rate=float(frame["target"].mean()),
        flagged_rate=float((frame["probability"] > FOLLOW_UP_THRESHOLD).mean()),
        mean_probability=float(frame["probability"].mean()),
    )
    return result


def run_once(engine, reference: pd.DataFrame, window_size: int, min_rows: int) -> dict | None:
    with engine.connect() as connection:
        rows = connection.execute(RECENT_PREDICTIONS, {"limit": window_size}).mappings().all()
    if len(rows) < min_rows:
        logger.info("Waiting for traffic: %d of %d predictions in the window.", len(rows), min_rows)
        return None

    window = pd.DataFrame(rows)
    current = pd.DataFrame(list(window["booking"]))
    drift = measure_drift(reference, current)
    labeled = window.dropna(subset=["true_label"])
    performance = measure_performance(labeled["true_label"], labeled["cancellation_probability"])

    with engine.begin() as connection:
        report_id = connection.execute(
            DriftReport.__table__.insert()
            .values(
                window_start=window["created_at"].min(),
                window_end=window["created_at"].max(),
                window_rows=len(window),
                drifted_features=drift["drifted_features"],
                total_features=drift["total_features"],
                share_drifted=drift["share_drifted"],
                dataset_drift=drift["dataset_drift"],
            )
            .returning(DriftReport.__table__.c.id)
        ).scalar_one()
        connection.execute(
            FeatureDrift.__table__.insert(),
            [{"report_id": report_id, **feature} for feature in drift["features"]],
        )
        if performance:
            connection.execute(PerformanceReport.__table__.insert().values(**performance))

    top = ", ".join(f"{f['feature']}={f['score']:.2f}" for f in drift["features"][:3])
    auc = performance["roc_auc"] if performance else None
    logger.info(
        "Window of %d: %d/%d features drifted (%.0f%%), top %s | ROC AUC %s",
        len(window), drift["drifted_features"], drift["total_features"],
        100 * drift["share_drifted"], top, "n/a" if auc is None else f"{auc:.3f}",
    )
    return {"drift": drift, "performance": performance}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # Evidently computes correlations on constant columns; the NaNs are harmless.
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    interval = float(os.getenv("MONITOR_INTERVAL_SECONDS", "15"))
    window_size = int(os.getenv("WINDOW_SIZE", "500"))
    min_rows = int(os.getenv("MIN_ROWS", "300"))
    reference, _ = load_unseen_pools()
    engine = engine_from_env()
    logger.info(
        "Comparing the latest %d predictions with %d reference bookings every %.0fs.",
        window_size, len(reference), interval,
    )
    while True:
        try:
            run_once(engine, reference, window_size, min_rows)
        except SQLAlchemyError:
            logger.exception("Database error; retrying next cycle.")
        time.sleep(interval)


if __name__ == "__main__":
    main()
