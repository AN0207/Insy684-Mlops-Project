import os
from uuid import UUID

import httpx
import pytest
from sqlalchemy import create_engine, text


@pytest.mark.skipif(not os.getenv("API_URL"), reason="Run with compose.api-test.yml")
def test_running_api_container(live_sample, database_url):
    with httpx.Client(base_url=os.environ["API_URL"], timeout=30) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json=live_sample["booking"])
        assert response.status_code == 200
        body = response.json()
        assert body["cancellation_probability"] == pytest.approx(
            live_sample["expected_probability"], abs=1e-8
        )
        assert body["flag_for_follow_up"] is False
        assert body["model_version"] == live_sample["model_version"]
        print("API response:", body)
        assert client.post("/predict", json={}).status_code == 422
        metrics = client.get("/metrics").text
        assert 'path="/predict",status="200"' in metrics
        assert 'path="/predict",status="422"' in metrics
        assert "http_request_duration_seconds_bucket" in metrics
    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            row = connection.execute(
                text(
                    "SELECT booking, cancellation_probability, flag_for_follow_up, "
                    "true_label, model_version FROM hotel_prediction_logs WHERE request_id = :request_id"
                ),
                {"request_id": UUID(body["request_id"])},
            ).one()
            assert row.booking == live_sample["booking"]
            assert row.cancellation_probability == body["cancellation_probability"]
            assert row.flag_for_follow_up is False
            assert row.true_label is None
            assert row.model_version == live_sample["model_version"]
            print("Saved prediction:", dict(row._mapping))
            connection.execute(
                text(
                    "UPDATE hotel_prediction_logs SET true_label = :label WHERE request_id = :request_id"
                ),
                {
                    "label": live_sample["true_label"],
                    "request_id": UUID(body["request_id"]),
                },
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT true_label FROM hotel_prediction_logs WHERE request_id = :request_id"
                    ),
                    {"request_id": UUID(body["request_id"])},
                )
                == live_sample["true_label"]
            )
    finally:
        engine.dispose()
