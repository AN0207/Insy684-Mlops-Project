# Hotel model API

Loads one registered `hotel-cancellation` pyfunc at startup. Each request scores one booking and saves its inputs and result in PostgreSQL before returning success.

## Run with Logan's registered model

Requires Docker with Compose. This starts the training/registry, API and database only; Antonin owns the final stack with the frontend and monitoring.

1. Copy `.env.example` to `.env`. Set `POSTGRES_PASSWORD` and use the same password in `DATABASE_URL`. Keep `.env` out of Git.
2. Run the training stack:

```sh
docker compose -f compose.training.yml up -d --build
docker compose -f compose.training.yml logs -f training
```

3. Wait for `Verified registered model: models:/hotel-cancellation/<version>`. Press Ctrl+C to leave the logs. Set `MODEL_VERSION` in `.env` to that printed version.
4. Start the API and PostgreSQL on the same network:

```sh
docker compose -f compose.training.yml -f compose.api.yml up -d --build --wait api
```

5. Open `http://localhost:8000/docs`, or send the shared booking:

```sh
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' --data-binary @examples/booking.json
```

PowerShell alternative:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType 'application/json' -Body (Get-Content examples/booking.json -Raw)
```

The response has this shape. The request ID changes on each call and the model version is the version you selected:

```json
{
  "request_id": "f26caeb8-dbe4-4b31-a0fb-4f750882f409",
  "cancellation_probability": 0.12636270,
  "flag_for_follow_up": false,
  "model_name": "hotel-cancellation",
  "model_version": "1"
}
```

The shared 12.6% result is from the Linux CI model. Retraining on another platform can give a slightly different probability; the API must match the exact registered version it loads.

Check the saved row:

```sh
docker compose -f compose.training.yml -f compose.api.yml exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT request_id, booking, cancellation_probability, flag_for_follow_up, model_version FROM hotel_prediction_logs ORDER BY created_at DESC LIMIT 1;"'
```

Stop these services when finished. Named volumes retain the registry and prediction records:

```sh
docker compose -f compose.training.yml -f compose.api.yml down
```

## Request and response

`POST /predict` accepts the 22 named fields in [booking.json](../examples/booking.json), directly as the JSON body. All fields are required. `children`, `country`, `agent` and `company` may be null. Numbers must be JSON numbers. Arrival dates must exist, counts and rates cannot be negative, and a booking needs at least one guest. New nonempty category values and shifted numeric inputs are allowed for drift testing.

The model receives one DataFrame row. `children`, `agent`, `company` and `adr` are converted to float64, matching the registered signature. Feature engineering is done inside the fitted model. Do not send `is_canceled` or post-booking fields such as `reservation_status` to the prediction endpoint.

`cancellation_probability` is between 0 and 1. `flag_for_follow_up` uses the unrounded probability **> 0.45**; exactly 0.45 is false. Antonin should multiply the probability by 100 and format one decimal place: the sample is **12.6%**.

Invalid bookings return 422, model failures return 500, and database failures return 503. A failed write never returns a successful prediction. Each successful call creates one row; retrying creates a new request ID.

`GET /health` checks the loaded model and database. `GET /metrics` exposes Prometheus metrics. `GET /docs` shows the request schema and an interactive form.

## Configuration for Antonin

Build `model_api/Dockerfile`, target `runtime`, and expose port 8000. [compose.api.yml](../compose.api.yml) supplies the API and PostgreSQL services for use with the existing training stack.

| Variable | Value |
| --- | --- |
| `DATABASE_URL` | Required PostgreSQL URL; plain `postgresql://` also works |
| `MLFLOW_TRACKING_URI` | Required; `http://mlflow:5000` on the shared Compose network |
| `MODEL_NAME` | Defaults to `hotel-cancellation` |
| `MODEL_VERSION` | Required positive numeric version from that registry |
| `CORS_ORIGINS` | Comma-separated browser origins, e.g. `http://localhost:8080` |

The API image uses `requirements-model.txt`, the same dependencies as training. Restart the API after changing the model version. A container can reach the API at `http://api:8000`; a browser on your computer uses `http://localhost:8000`.

## Database and metrics for Asad

The API creates **`hotel_prediction_logs`** at startup. The old digits table `prediction_logs` is left untouched; hotel monitoring must use the new table.

| Column | Content |
| --- | --- |
| `request_id` | UUID returned to the caller |
| `created_at` | Insertion timestamp with time zone |
| `booking` | JSONB object containing the 22 booking fields |
| `cancellation_probability` | Full numeric probability |
| `flag_for_follow_up` | Boolean from the 45% decision rule |
| `true_label` | Nullable integer: 1 canceled, 0 not canceled |
| `model_name`, `model_version` | Deployed model |
| `inference_ms` | Model inference time in milliseconds |

For bookings with known outcomes, keep the true label outside the API request and update it by returned request ID with a parameterized query:

```python
connection.execute(
    text("UPDATE hotel_prediction_logs SET true_label = :label WHERE request_id = :request_id"),
    {"label": known_outcome, "request_id": request_id},
)
```

Commit that transaction. Exclude rows with missing labels from performance calculations. For ROC AUC use the probability; for binary metrics use `flag_for_follow_up` as 0/1. Do not replace the true label with a predicted value. Drift/performance summaries belong in separate tables.

Prometheus should scrape `api:8000/metrics`. The existing names and labels are retained: `http_requests_total{method,path,status}`, `http_errors_total{method,path,status}` for status >= 400, and `http_request_duration_seconds{method,path}` for whole-request latency. Filter `path="/predict"`. Scrapes are excluded, unknown paths share `__unmatched__`, and counters reset on restart. Use one Uvicorn worker per container.

## Integration tests

The disposable test stack trains the same hotel ensemble on the same chronological splits, registers the pyfunc in an HTTP MLflow server, starts the API and PostgreSQL, then sends the held-out sample and checks the saved record and metrics.

```sh
export POSTGRES_PASSWORD=disposable-local-test-password
docker compose -p api-check -f compose.api-test.yml up -d --build --wait --wait-timeout 900 api
docker compose -p api-check -f compose.api-test.yml run --build --rm tests
docker compose -p api-check -f compose.api-test.yml down -v --remove-orphans
unset POSTGRES_PASSWORD
```

Only this test command uses `down -v`; its named volumes contain disposable test data. The test registry starts at model version 1. Clean up the test stack before starting another fresh test.

For component tests, install `requirements-api-test.txt`, set `TEST_DATABASE_URL` to a disposable PostgreSQL database, then run `python -m pytest tests/model_api/test_api.py -v`. These tests train/register the actual hotel model once and delete rows from the test hotel table. GitHub Actions runs component tests and the separate Docker integration test for each PR.
