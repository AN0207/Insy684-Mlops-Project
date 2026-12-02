import json
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from model_api.app import PredictionRequest, Settings, create_app
from model_api.storage import PredictionLog


def test_registered_hotel_model_prediction_is_persisted(api):
    client, app, sample = api
    with patch("model_api.app.mlflow.pyfunc.load_model") as loader:
        response = client.post("/predict", json=sample["booking"])
        loader.assert_not_called()
    assert response.status_code == 200
    body = response.json()
    assert sample["booking"] == json.loads(Path("examples/booking.json").read_text())
    assert body["cancellation_probability"] == pytest.approx(
        sample["expected_probability"], abs=1e-8
    )
    assert body["flag_for_follow_up"] is False
    assert body["model_name"] == "hotel-cancellation"
    assert body["model_version"] == sample["model_version"]
    with Session(app.state.engine) as session:
        row = session.get(PredictionLog, UUID(body["request_id"]))
        assert row.booking == sample["booking"]
        assert row.cancellation_probability == body["cancellation_probability"]
        assert row.flag_for_follow_up is False
        assert row.true_label is None
        assert row.model_name == body["model_name"]
        assert row.model_version == body["model_version"]
        assert row.created_at.tzinfo is not None
        assert row.inference_ms >= 0


@pytest.mark.parametrize("field", ["hotel", "agent", "company", "children", "adr"])
def test_missing_fields_have_no_database_side_effect(api, field):
    client, app, sample = api
    booking = dict(sample["booking"])
    booking.pop(field)
    assert client.post("/predict", json=booking).status_code == 422
    with Session(app.state.engine) as session:
        assert session.scalar(select(PredictionLog)) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"lead_time": -1},
        {"lead_time": "1"},
        {"adults": True},
        {"children": 0.5},
        {"adr": -1},
        {"agent": -1},
        {"is_repeated_guest": 2},
        {"arrival_date_month": "may"},
        {"arrival_date_month": "February", "arrival_date_day_of_month": 30},
        {"adults": 0, "children": 0, "babies": 0},
        {"meal": " "},
        {"reservation_status": "Canceled"},
        {"is_canceled": 1},
    ],
)
def test_invalid_bookings_are_rejected(api, changes):
    client, _, sample = api
    response = client.post("/predict", json=sample["booking"] | changes)
    assert response.status_code == 422


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "85"])
def test_rate_must_be_a_finite_number(registered_model, value):
    _, sample = registered_model
    with pytest.raises(ValueError):
        PredictionRequest(**(sample["booking"] | {"adr": value}))


def test_nullable_fields_and_shifted_inputs_work_with_registered_model(api):
    client, app, sample = api
    booking = sample["booking"] | {
        "children": None,
        "country": None,
        "agent": 240,
        "company": 67,
        "lead_time": 800,
        "market_segment": "New segment",
        "adr": 1000,
    }
    response = client.post("/predict", json=booking)
    assert response.status_code == 200
    assert 0 <= response.json()["cancellation_probability"] <= 1
    with Session(app.state.engine) as session:
        row = session.get(PredictionLog, UUID(response.json()["request_id"]))
        assert row.booking == booking
        assert row.true_label is None


@pytest.mark.parametrize(
    "probability,flag", [(0, False), (0.45, False), (0.45000001, True), (1, True)]
)
def test_follow_up_uses_unrounded_probability(api, probability, flag):
    client, app, sample = api
    with patch.object(app.state.model, "predict", return_value=np.array([probability])):
        response = client.post("/predict", json=sample["booking"])
    assert response.status_code == 200
    assert response.json()["cancellation_probability"] == probability
    assert response.json()["flag_for_follow_up"] is flag
    with Session(app.state.engine) as session:
        row = session.get(PredictionLog, UUID(response.json()["request_id"]))
        assert row.flag_for_follow_up is flag


@pytest.mark.parametrize(
    "output", [[-0.01], [1.01], [float("nan")], [float("inf")], [], [[0.2]], [0.2, 0.3]]
)
def test_invalid_model_output_is_not_saved(api, output):
    client, app, sample = api
    with patch.object(app.state.model, "predict", return_value=np.array(output)):
        response = client.post("/predict", json=sample["booking"])
    assert response.status_code == 500
    with Session(app.state.engine) as session:
        assert session.scalar(select(PredictionLog)) is None


def test_database_commit_failure_does_not_return_success(api):
    client, _, sample = api
    with patch(
        "sqlalchemy.orm.session.SessionTransaction.commit",
        side_effect=OperationalError("", {}, Exception("private database details")),
    ):
        response = client.post("/predict", json=sample["booking"])
    assert response.status_code == 503
    assert "could not be saved" in response.json()["detail"]
    assert "private database details" not in response.text
    assert 'status="503"' in client.get("/metrics").text


def test_inference_failure_returns_error_and_does_not_log(api):
    client, app, sample = api
    with patch.object(
        app.state.model, "predict", side_effect=MlflowException("private details")
    ):
        response = client.post("/predict", json=sample["booking"])
    assert response.status_code == 500
    assert "private details" not in response.text
    with Session(app.state.engine) as session:
        assert session.scalar(select(PredictionLog)) is None


def test_metrics_include_requests_latency_and_validation_errors(api):
    client, _, sample = api
    client.post("/predict", json=sample["booking"])
    client.post("/predict", json={})
    client.get("/unrecognised/path")
    metrics = client.get("/metrics").text
    assert (
        'http_requests_total{method="POST",path="/predict",status="200"} 1.0' in metrics
    )
    assert (
        'http_errors_total{method="POST",path="/predict",status="422"} 1.0' in metrics
    )
    assert (
        'http_request_duration_seconds_count{method="POST",path="/predict"} 2.0'
        in metrics
    )
    assert 'path="__unmatched__"' in metrics
    assert 'path="/unrecognised/path"' not in metrics
    assert 'path="/metrics"' not in metrics


def test_health_checks_database_and_model(api):
    client, app, sample = api
    assert client.get("/health").json() == {
        "status": "ok",
        "model_name": "hotel-cancellation",
        "model_version": sample["model_version"],
    }
    with patch.object(
        app.state.engine, "connect", side_effect=OperationalError("", {}, Exception())
    ):
        assert client.get("/health").status_code == 503


def test_missing_registered_version_fails_startup(database_url, registered_model):
    tracking_uri, _ = registered_model
    with (
        pytest.raises(MlflowException, match="not found"),
        TestClient(
            create_app(Settings(database_url, tracking_uri, model_version="999"))
        ),
    ):
        pass


def test_frontend_cors(database_url, registered_model):
    tracking_uri, sample = registered_model
    app = create_app(
        Settings(
            database_url,
            tracking_uri,
            model_version=sample["model_version"],
            cors_origins=("http://localhost:8080",),
        )
    )
    with TestClient(app) as client:
        response = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:8080",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 200
        assert (
            response.headers["access-control-allow-origin"] == "http://localhost:8080"
        )
