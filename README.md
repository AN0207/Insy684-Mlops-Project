# Hotel booking cancellation prediction · INSY 684

A hotel employee enters a booking and sees its probability of cancellation. The decision rule flags bookings with a probability **above 45%** for follow-up. The model scores each booking using information available when it was made. We use the same held-out booking throughout integration: the model returns **0.12636270**, the page should show **12.6%**, and the follow-up flag should be **false**.

## What is ready

| Completed on `main` | Result | Evidence |
| --- | --- | --- |
| Hotel training and model registry · Logan | Prefect trains the Extra Trees V2 and MLP V0 ensemble. MLflow tracks the runs and registers the fitted model. The reloaded model scores the sample booking at **12.6%**. Test ROC AUC is **0.8040** on 17,088 held-out bookings. | [Training flow](hotel_training_flow.py) · [Training notebook](notebooks/hotel_cancellation_prediction_MLflow.ipynb) · [Dataset](data/README.md) |
| Training tests and image publishing · Logan | Eight unit tests cover validation and model behavior, including six hotel-specific tests. The Docker integration test trains and reloads the registered model. GitHub Actions has published the training and existing API images. | [Hotel tests](tests/test_hotel_training.py) · [Training CI](.github/workflows/ci.yml) · [API CI](.github/workflows/model-api.yml) · [Publishing workflow](.github/workflows/publish.yml) · [Training image](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/46577871537/job/142406051673) · [API image](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/46577871664/job/142405608887) |

## Team deliverables in integration order

The hotel API accepts the shared booking, loads the registered model, stores predictions in PostgreSQL and exposes request metrics. The traffic simulator, Evidently monitor, Prometheus and Grafana dashboard join the full-stack Compose file; see the [monitoring guide](docs/monitoring.md).

The hotel API reuses the earlier FastAPI service and metrics. [API code](model_api/app.py) · [Database code](model_api/storage.py) · [Run the API and check its saved prediction](docs/model-api.md)

| Assigned to | Next task | How to show it works |
| --- | --- | --- |
| **Logan Jiang** · Training and CI/CD | The Prefect training flow, MLflow experiments and registered hotel model are ready. Give Dario the model version and sample booking. Add the frontend image to the existing GitHub Actions workflow once Antonin’s Dockerfile is ready. | Reload the model and score the sample. PR checks run lint and tests. After a merge to `main`, Actions publishes the project images to GitHub Container Registry. |
| **Dario Guo** · Prediction API and database | Implemented on `feature/model-api`: `POST /predict` accepts the 22 booking fields, calls the registered hotel pyfunc and saves the result in `hotel_prediction_logs`. `/metrics` retains the existing metric names. [Request, response and database handoff](docs/model-api.md). | Send the sample booking to the API, get a cancellation probability back, and find that prediction in the database. Share the working request and response with Antonin and Asad. |
| **Antonin Laferrière-Mailfait** · Web page and Docker Compose | On `feature/prediction-frontend`, build one editable booking form in its own container. It can start with the sample values. Call Dario’s API and show the probability as a percentage. Bring all services together in `docker-compose.yml`. | `docker compose up` starts the full project. Submit the sample in the browser to see **12.6%**. An invalid entry shows a helpful message. `docker compose down` stops the services. |
| **Asad Nadeem** · Traffic and monitoring | Implemented on `feature/traffic-simulator`: a simulator sends unseen held-out bookings to `POST /predict` in normal or drift mode and records each real outcome by `request_id`. Evidently measures input drift and model performance every 15 seconds and saves both in PostgreSQL. Prometheus scrapes the API metrics. Grafana provisions one dashboard and three alerts from code. [Monitoring guide](docs/monitoring.md). | `docker compose up` starts the simulator, Evidently monitor, Prometheus and Grafana with the rest of the stack. Open http://localhost:3000, then run `TRAFFIC_MODE=drift docker compose up -d traffic-simulator` and watch **Input drift detected** fire. The screenshots are under [Monitoring dashboard](#monitoring-dashboard). |

**How the final demo will work.** Imagine a hotel employee checking one reservation. Logan supplies the trained model. The employee edits the reservation on Antonin’s page and clicks **Predict**. Dario’s API asks the model for a score, saves the result and sends it back. For our sample, the employee sees **12.6% chance of cancellation**. Asad then sends a batch of bookings, changes the mix, and shows when the dashboard raises an alert.

**Where to start.** Follow the [API instructions](docs/model-api.md) to run the registered model, send the sample and check its database row. Antonin and Asad can use the documented request/response, `hotel_prediction_logs` table and unchanged metrics to connect their parts.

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

Use this JSON as the request body for `POST /predict`; the same request is saved in [examples/booking.json](examples/booking.json). Keep `agent` and `company` present when null.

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

**Hotel response.** Return the numeric `cancellation_probability` and Boolean `flag_for_follow_up` to the form. The existing `request_id` can help Asad match a prediction with its known outcome. The API can also include `model_version` for reference. For this booking, expect a probability close to **0.12636270** and `false`. The API applies `probability > 0.45` before rounding. The frontend formats the probability as a percentage.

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

## Monitoring dashboard

One Grafana dashboard at http://localhost:3000 shows request rate, latency and errors from Prometheus, plus Evidently drift and model performance from PostgreSQL. The dashboard, data sources and alert rules are code in [monitoring/grafana](monitoring/grafana). [How to run the demo and how drift is measured](docs/monitoring.md).

**Normal traffic.** Unseen bookings from the held-out period: only 0–5% of features drift, the data stays **STABLE** and ROC AUC stays around 0.82, close to the offline 0.804.

![Grafana dashboard during normal traffic](docs/images/grafana-normal.png)

**Drift turned on.** `TRAFFIC_MODE=drift docker compose up -d traffic-simulator` switches to long-lead, higher-priced travel-agency bookings. Roughly half the features drift, the **Input drift detected** alert fires, and ROC AUC falls below 0.72.

![Grafana dashboard showing the drift alert](docs/images/grafana-drift-alert.png)

## Final team check

Use one public GitHub repository. For each change, open a feature PR with what changed and how it was tested. Each member authors a PR and reviews another member's PR with a substantive comment. Wait for approval and green checks, then merge with a merge commit or rebase. Keep local credentials in an ignored `.env` and CI credentials in GitHub Actions secrets.

For the final demo, start the default stack, score the shared booking in the browser, find its prediction in PostgreSQL, run normal traffic, then enable drift and show the Grafana alert. Add the two screenshots and verified commands here when the services are merged.

[Original INSY 674 modeling project](https://github.com/LoganJiangCa/Hotel-Cancellation-Prediction)
