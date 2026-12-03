# Hotel booking cancellation prediction · INSY 684

A hotel employee enters a reservation and sees its estimated chance of cancellation. The model uses information available at booking time. An unrounded probability **above 45%** flags the reservation for follow-up.

## What is ready

The prediction demo runs on `main`. In the Linux integration test, the booking form’s `/predict` route returned **12.6%** for the sample reservation, with **no follow-up**. The same route rejected an invalid booking with HTTP 422. [Core stack test](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/47005238758/job/143908466147)

| Completed on `main` | What works | Evidence |
| --- | --- | --- |
| Hotel training and model registry · Logan | Prefect trains the Extra Trees V2 and MLP V0 ensemble. MLflow records the runs and registers the fitted model. Test ROC AUC was **0.8040** on 17,088 held-out bookings. | [Flow](hotel_training_flow.py) · [Notebook](notebooks/hotel_cancellation_prediction_MLflow.ipynb) · [Dataset](data/README.md) |
| Tests and image publishing · Logan | Eight unit tests cover validation and model behavior. A Docker test trains and reloads the registered model. GitHub Actions publishes the training and API images to GitHub Container Registry (GHCR). | [Unit tests](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/47005239119/job/143908466636) · [Training image](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/47005239119/job/143909857357) · [API image](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/47005238857/job/143909990641) |
| Hotel prediction API · Dario | FastAPI accepts 22 booking fields, scores the reservation with the registered model and saves the prediction in PostgreSQL. `/metrics` exposes request counts, latency and errors. | [Merged PR #14](https://github.com/LoganJiangCa/Insy684-Mlops-Project/pull/14) · [API and database integration test](https://github.com/LoganJiangCa/Insy684-Mlops-Project/actions/runs/47005238857/job/143908466587) |
| Booking form and core Docker Compose · Antonin | The editable form calls the API and displays the cancellation probability. Compose starts MLflow, training, PostgreSQL, the API and the frontend together. | [Merged PR #15](https://github.com/LoganJiangCa/Insy684-Mlops-Project/pull/15) · [Default Compose file](docker-compose.yml) |
| Traffic and monitoring · Asad | A simulator sends unseen held-out bookings to `POST /predict` in normal or drift mode and records each real outcome by `request_id`. Evidently measures input drift and model performance every 15 seconds and saves both in PostgreSQL. Prometheus scrapes the API metrics. Grafana provisions one dashboard and three alerts from code. All four services join the default Compose file. | [Monitoring guide](docs/monitoring.md) · [Dashboard screenshots](#monitoring-dashboard) · [Monitoring workflow](.github/workflows/monitoring.yml) |

## Team deliverables in integration order

| Owner | Remaining work | How to check it |
| --- | --- | --- |
| **Asad Nadeem** · Traffic and monitoring | Done: simulator, Evidently drift and performance reports in PostgreSQL, Prometheus scraping `api:8000/metrics`, and the Grafana dashboard and alerts. [Monitoring guide](docs/monitoring.md) | Open http://localhost:3000, run `TRAFFIC_MODE=drift docker compose up -d traffic-simulator`, and watch **Input drift detected** fire. The two screenshots are under [Monitoring dashboard](#monitoring-dashboard). |
| **Antonin Laferrière-Mailfait and Asad** · Final Compose integration | Done: `traffic-simulator`, `drift-monitor`, `prometheus` and `grafana` are in the default Compose file. | `docker compose up -d --build` starts the prediction and monitoring services together; `docker compose down` stops them. |
| **Logan Jiang** · Frontend image publishing | Connect the existing frontend Dockerfile to the GHCR publishing workflow. The current frontend workflow builds and tests the image. | After a merge to `main`, verify the frontend publish job succeeds alongside the training and API publish jobs. |

**Monitoring.** The simulator matches each held-out booking’s known outcome to its saved prediction using the returned `request_id` and the `true_label` column in `hotel_prediction_logs`. [Database and metrics guide](docs/model-api.md#database-and-metrics-for-asad) · [Monitoring guide](docs/monitoring.md)

## Run the hotel model today

1. Start Docker and open the repository root on `main`. For a first run, copy `.env.example` to `.env`. Set `POSTGRES_PASSWORD` and put the same password in `DATABASE_URL`. If you already have a local `.env`, use its existing database credentials. Default Compose picks up the model version from training automatically.
2. Run `docker compose up -d --build`. The first start trains and registers the model. To see progress, run `docker compose logs -f training`. Training should exit with code 0. `Ctrl+C` leaves the log viewer.
3. Open the [booking form](http://localhost:8080) and click **Predict cancellation**. The sample gives **12.6%** with the Linux reference model. Change a booking field and submit again to get a new prediction. The API saves each successful prediction in PostgreSQL. [API and database instructions](docs/model-api.md)
4. Open [MLflow](http://localhost:5000) to compare the runs in **Experiments → Hotel-Cancellation-Prediction** or inspect **Models → hotel-cancellation**. When finished, run `docker compose down`. The named volumes retain the registry and prediction records.

To run training alone, use `docker compose -f compose.training.yml up -d --build` and stop it with `docker compose -f compose.training.yml down`. To run the training unit tests locally, install the model dependencies with `python -m pip install -r requirements-model.txt`, then run `python -m unittest discover -s tests -v`.

**Find the checks on GitHub.** Open **Actions**, select a workflow, then a run and its job. Choose **CI → Unit tests** for training checks, **Model API → container-integration** for the API and database, or **Prediction frontend → stack** for the full prediction path. The successful `main` publish jobs push `/training` and `/model-api` to `ghcr.io/loganjiangca/insy684-mlops-project` with the commit SHA and `latest` tags.

## Shared booking for the API, form and simulator

Use this JSON as the request body for `POST /predict`. The form and integration test use the same [sample booking](examples/booking.json). Keep `agent` and `company` present when null.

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

**Hotel response.** The API returns `request_id`, `model_name`, `model_version`, `cancellation_probability` and `flag_for_follow_up`. For this booking, the Linux reference probability is **0.12636270** and the flag is `false`. The frontend displays the probability as a percentage rounded to one decimal place.

**Model loading.** The default Compose stack passes the exact registered version from training to the API. The API loads the MLflow pyfunc once at startup and sends each booking to it as one row. The model handles feature engineering and both classifiers. The example below shows the prediction call. [API implementation](model_api/app.py)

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

**Available on `main`.** The booking form calls the API, which loads the registered model and saves each prediction in PostgreSQL.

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

**Monitoring.** The simulator sends normal or drifted traffic, Evidently writes drift and performance reports to PostgreSQL, Prometheus scrapes `/metrics`, and Grafana shows both and raises the alerts. [Monitoring guide](docs/monitoring.md)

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

To demonstrate the full stack, submit the sample in the browser and find its request ID in PostgreSQL. Then open Grafana at http://localhost:3000 during normal traffic, run `TRAFFIC_MODE=drift docker compose up -d traffic-simulator`, and show the drift alert firing. The screenshots above were taken this way by the Monitoring workflow.

[Original INSY 674 modeling project](https://github.com/LoganJiangCa/Hotel-Cancellation-Prediction)
