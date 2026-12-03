"""Tests for the traffic simulator and the Evidently drift monitor.

Run with: python -m pytest tests/monitoring -v
(needs requirements-api.txt and requirements-monitoring.txt)
"""

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from model_api.app import PredictionRequest
from monitoring.data import (
    FEATURES,
    drift_weights,
    invalid_request,
    load_unseen_pools,
    sample_drifted,
    sample_normal,
    to_request,
)
from monitoring.drift_monitor import measure_drift, measure_performance
from monitoring.traffic import parse_args


@pytest.fixture(scope="module")
def pools():
    return load_unseen_pools()


def test_pools_are_disjoint_halves_of_the_unseen_period(pools):
    reference, traffic = pools
    assert abs(len(reference) - len(traffic)) <= 1
    assert list(traffic.columns) == FEATURES + ["is_canceled"]
    # Every booking in both halves arrives in the held-out test period.
    assert set(reference["arrival_date_year"]) == {2017}
    assert set(traffic["arrival_date_month"]) <= {"May", "June", "July", "August"}


@pytest.mark.parametrize("mode", ["normal", "drift"])
def test_simulated_bookings_match_the_api_contract(pools, mode):
    _, traffic = pools
    rng = np.random.default_rng(1)
    weights = drift_weights(traffic)
    for _ in range(300):
        row = sample_drifted(traffic, rng, weights) if mode == "drift" else sample_normal(traffic, rng)
        body = to_request(row)
        assert list(body) == FEATURES
        assert "is_canceled" not in body  # The outcome is never sent to the API.
        PredictionRequest.model_validate_json(json.dumps(body))


def test_invalid_bookings_are_rejected_by_the_api_contract(pools):
    _, traffic = pools
    rng = np.random.default_rng(2)
    for _ in range(50):
        with pytest.raises(ValidationError):
            body = invalid_request(sample_normal(traffic, rng), rng)
            PredictionRequest.model_validate_json(json.dumps(body))


def test_drift_mode_changes_the_booking_mix(pools):
    _, traffic = pools
    rng = np.random.default_rng(3)
    weights = drift_weights(traffic)
    drifted = pd.DataFrame([sample_drifted(traffic, rng, weights) for _ in range(1000)])
    assert drifted["lead_time"].mean() > 2 * traffic["lead_time"].mean()
    assert drifted["adr"].mean() > 1.3 * traffic["adr"].mean()
    assert drifted["hotel"].eq("City Hotel").mean() > traffic["hotel"].eq("City Hotel").mean()


def test_evidently_flags_drift_only_in_drift_mode(pools):
    reference, traffic = pools
    rng = np.random.default_rng(4)
    normal = pd.DataFrame([sample_normal(traffic, rng) for _ in range(500)])
    weights = drift_weights(traffic)
    drifted = pd.DataFrame([sample_drifted(traffic, rng, weights) for _ in range(500)])

    calm = measure_drift(reference, normal)
    shifted = measure_drift(reference, drifted)

    assert calm["total_features"] == len(FEATURES)
    assert calm["share_drifted"] < 0.15 and not calm["dataset_drift"]
    assert shifted["share_drifted"] >= 0.3 and shifted["dataset_drift"]
    drifted_names = {f["feature"] for f in shifted["features"] if f["drifted"]}
    assert {"lead_time", "adr"} <= drifted_names
    assert shifted["features"][0]["score"] >= shifted["features"][-1]["score"]


def test_evidently_performance_matches_sklearn_with_the_api_rule():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 2, 400)
    probabilities = np.clip(labels * 0.35 + rng.random(400) * 0.65, 0, 1)
    result = measure_performance(labels, probabilities)
    flags = probabilities > 0.45
    assert result["labeled_rows"] == 400
    assert result["roc_auc"] == pytest.approx(roc_auc_score(labels, probabilities))
    assert result["precision"] == pytest.approx(precision_score(labels, flags))
    assert result["recall"] == pytest.approx(recall_score(labels, flags))
    assert result["f1"] == pytest.approx(f1_score(labels, flags))
    assert result["flagged_rate"] == pytest.approx(flags.mean())


def test_performance_skips_roc_auc_with_one_class_and_handles_empty_windows():
    assert measure_performance([], []) is None
    result = measure_performance([0, 0, 0], [0.1, 0.2, 0.6])
    assert result["roc_auc"] is None
    assert result["actual_cancel_rate"] == 0


def test_simulator_settings_are_validated():
    assert parse_args(["--mode", "drift", "--rate", "2"]).mode == "drift"
    with pytest.raises(SystemExit):
        parse_args(["--mode", "chaos"])
    with pytest.raises(SystemExit):
        parse_args(["--rate", "0"])
