# Hotel booking cancellation prediction · INSY 684

A hotel employee enters a booking and sees its probability of cancellation. The decision rule flags bookings with a probability **above 45%** for follow-up. The model scores each booking using information available when it was made. We use the same held-out booking throughout integration: the model returns **0.12636270**, the page should show **12.6%**, and the follow-up flag should be **false**.

## What is ready

| Component | On `main` | Evidence or next step |
| --- | --- | --- |
| Hotel training and registry · Logan | Prefect reads and validates the CSV, splits by arrival date, fits Extra Trees V2 and MLP V0, and averages their probabilities equally. MLflow records the ensemble and both member runs, registers the model with its preprocessing, and verifies it after reloading. The final fit uses 70,141 bookings. Test ROC AUC is **0.8040** on 17,088 later bookings. | Dario can load the registered version today using the steps below. [Training flow](hotel_training_flow.py) · [Training notebook](notebooks/hotel_cancellation_prediction_MLflow.ipynb) · [Dataset and attribution](data/README.md) |
| Tests and image publishing · Logan | Eight unit tests cover data validation and model behavior, including six hotel-specific tests. Ruff and unit tests run on pushes and PRs. The training integration check trains and reloads the registered model in Docker. The `main` publish jobs are configured for training and API. | **Open:** both image pushes for PR #9's merge returned `denied` from GHCR after their tests passed. Local Compose can build from source. [Training publish log](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/46576623650/job/142401579937) · [API publish log](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/46576623731/job/142401364846) [Hotel tests](tests/test_hotel_training.py) · [Training CI](.github/workflows/ci.yml) · [Model API CI](.github/workflows/model-api.yml) · [GHCR publisher](.github/workflows/publish.yml) |
| API foundation · Dario | The check-in FastAPI service accepts 64 digit pixels. It already has PostgreSQL prediction logs, request IDs, health checks, Prometheus metrics, a runtime Dockerfile and a container integration test. | Adapt the request, model loader and database record to hotel bookings. [Current API](model_api/app.py) · [Current storage](model_api/storage.py) · [Digits demo instructions](docs/model-api.md) |
| Web, full-stack Compose and monitoring · Antonin and Asad | The frontend and simulator task branches exist. The Compose files on `main` currently cover hotel training and the API test environment. | Deliver the hotel form, default full-stack Compose file, simulator, monitoring configuration, alert and two screenshots. |

**Team sequence:** reproduce the sample locally → connect the hotel API → demonstrate the form and drift alert.

## Run the hotel model today

From the repository root with Docker running:

```sh
docker compose -f compose.training.yml up -d --build
docker compose -f compose.training.yml logs -f training
```

1. Wait for `Verified registered model: models:/hotel-cancellation/<version>`. Keep the **version printed on your machine**. Look for `Sample probability: 0.12636270 | Test ROC AUC: 0.8040`. [Verified Docker run](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/46576365666/job/142399729879)
2. Open [local MLflow](http://127.0.0.1:5000). In **Experiments → Hotel-Cancellation-Prediction**, expand **prefect-extra-trees-mlp** to compare **extra-trees-v2** and **mlp-v0**. In **Models → hotel-cancellation**, open the printed version. If port 5000 is occupied, set `$env:HOTEL_MLFLOW_PORT = "5001"` in PowerShell before starting Compose and visit port 5001.
3. Keep MLflow running while testing the API. When finished, run `docker compose -f compose.training.yml down`. The named volume preserves the registry and artifacts.

To run unit tests locally, install `python -m pip install -r requirements-model.txt`, then run `python -m unittest discover -s tests -v`. To see CI in GitHub, open **Actions → CI → select a run → Unit tests** or **training-integration**. For the API and database test, choose **Actions → Model API → select a run → container-integration**. On a successful `main` publish job, GHCR image names end in `/training` and `/model-api` under `ghcr.io/loganjiangca/insy684-mlops-project`, tagged with `latest` and the commit SHA.

## Shared booking for the API, form and simulator

Use this JSON as the **proposed hotel request body** for `POST /predict`. Dario will implement it in the hotel API. Keep `agent` and `company` present when null.

```json
{
  "hotel": "Resort Hotel", "lead_time": 1,
  "arrival_date_year": 2017, "arrival_date_month": "May", "arrival_date_day_of_month": 5,
  "stays_in_weekend_nights": 0, "stays_in_week_nights": 1,
  "adults": 1, "children": 0.0, "babies": 0,
  "meal": "BB", "country": "PRT", "market_segment": "Direct",
  "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
  "reserved_room_type": "D", "deposit_type": "No Deposit",
  "agent": null, "company": null, "customer_type": "Transient", "adr": 85.0
}
```

**Hotel response to implement:** return `request_id`, `model_version`, numeric `cancellation_probability` and Boolean `flag_for_follow_up`. For this booking, expect a probability close to **0.12636270** and `false`. The API applies `probability > 0.45` before rounding. The frontend formats the probability as a percentage.

**Using Logan's model in the API.** On the shared Compose network, set `MLFLOW_TRACKING_URI=http://mlflow:5000`, `MODEL_NAME=hotel-cancellation` and `MODEL_VERSION` to the printed version in that registry. From the host, use `http://127.0.0.1:5000` or the configured host port instead. Load the pyfunc once at API startup. For each request, pass its 22 named fields as one row. The fitted model handles feature engineering and both classifiers.

```python
import os

import mlflow
import pandas as pd

# At API startup, load the version produced by the training flow.
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
model = mlflow.pyfunc.load_model(f"models:/hotel-cancellation/{os.environ['MODEL_VERSION']}")

# Inside the endpoint, booking is the validated JSON object shown above.
frame = pd.DataFrame([booking]).astype(dict.fromkeys(["children", "agent", "company", "adr"], "float64"))
probability = float(model.predict(frame)[0])
```

## Team deliverables in integration order

| Owner | Build or reuse | Done when |
| --- | --- | --- |
| **Logan Jiang — training, MLflow and CI/CD** | Review GHCR write access for the repository and both package paths, then rerun the failed publish jobs. Help Dario reproduce the sample from the same registry. Connect Antonin's frontend runtime image to the publisher when its Dockerfile lands. | Another teammate can reload the hotel model from the local registry. The training and API jobs finish successfully on `main` and both images can be pulled by commit tag. Check the frontend image the same way once added. [Merged training and publishing work](https://github.com/LoganJiangCa/Insy684-Mlops-Project/pull/9) |
| **Dario Guo — hotel API and PostgreSQL** · `feature/model-api` | Replace the pixel validator and sklearn digits loader with the booking schema and pyfunc call above. Keep `/health`, `/metrics` and request IDs. Store named booking inputs, numeric probability, model version and timestamp in PostgreSQL. Update the environment example, API docs and container test for hotels. Share one working request and response with Antonin and Asad. | A real HTTP call with the sample returns **12.6%** and the matching record can be found by `request_id`. An invalid booking gets a clear validation error. The integration test checks both the response and the saved row. |
| **Antonin Laferrière-Mailfait — frontend and Docker Compose** · `feature/prediction-frontend` | Build one page with **Load example** and **Predict**. Prefill the 22 fields so staff can edit a few and submit. Call Dario's endpoint, display the percentage and handle a validation error. Add a frontend runtime Dockerfile and the default `docker-compose.yml`. Reuse the training/MLflow services and volume, API and database, then add Asad's services. | From a clean checkout, `docker compose up` starts the full stack locally. The API waits for a registered hotel model. The browser displays **12.6%** after a real request. Document the frontend and Grafana URLs and verify `docker compose down` stops the stack. |
| **Asad Nadeem — simulated traffic, monitoring and alerts** · `feature/traffic-simulator` | Use held-out bookings from the test split. Send ordinary held-out rows for normal traffic. For drift, sample more real long-lead bookings so their actual outcomes stay valid. Send the same 22 inputs to Dario's API and join known `is_canceled` labels to predictions by request ID for evaluation. Compare the input distribution with a reference from the development data. | Evidently writes input drift and a labeled performance metric (e.g. Brier score) to PostgreSQL. Prometheus scrapes `api:8000/metrics`. One provisioned Grafana dashboard shows request rate, latency, errors, drift and performance. Switching to drift traffic visibly fires one alert. Commit the dashboard and alert config; add **normal** and **drift + alert** screenshots to this README with the exact simulator commands. |

Dario's first working hotel response unblocks the final integration. Antonin can build the form and Asad can prepare the two traffic samples in parallel using the JSON above. Refresh an existing task branch from current `main` before building on the hotel model.

## Architecture for the final local demo

The diagrams describe the intended full stack. The status table above shows which connections can already be run from this repository.

```mermaid
flowchart TD
    D["Hotel bookings CSV"] --> T["Prefect training flow"]
    T -->|"Parameters and metrics"| E["MLflow Tracking"]
    T -->|"Register fitted ensemble"| R["MLflow Model Registry"]
    F["Staff booking form"] -->|"POST /predict"| A["Hotel model API"]
    A -->|"Load version"| R
    A -->|"Probability and follow-up flag"| F
    A -->|"Save booking and prediction"| P["PostgreSQL"]
```

```mermaid
flowchart TD
    S["Normal or drifted traffic"] -->|"Booking inputs"| A["Hotel model API"]
    S -->|"Known outcomes by request ID"| P["PostgreSQL"]
    A -->|"Inputs and predictions"| P
    P -->|"Predictions and outcomes"| E["Evidently"]
    E -->|"Drift and performance"| P
    M["Prometheus"] -->|"Scrape /metrics"| A
    G["Grafana dashboard and alert"] -->|"Request rate, latency, errors"| M
    G -->|"Drift and performance"| P
```

## Final team check

Use one public GitHub repository. For each change, open a feature PR with what changed and how it was tested. Each member authors a PR and reviews another member's PR with a substantive comment. Wait for approval and green checks, then merge with a merge commit or rebase. Keep local credentials in an ignored `.env` and CI credentials in GitHub Actions secrets.

For the final demo, start the default stack, score the shared booking in the browser, find its prediction in PostgreSQL, run normal traffic, then enable drift and show the Grafana alert. Add the two screenshots and verified commands here when the services are merged.

[Original INSY 674 modeling project](https://github.com/LoganJiangCa/Hotel-Cancellation-Prediction)
