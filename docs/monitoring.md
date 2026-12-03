# Traffic and monitoring · Asad

A simulator sends unseen bookings to the hotel API and records their real outcomes. Evidently measures input drift and model performance, and saves both in PostgreSQL. Prometheus collects the API's request metrics. One Grafana dashboard shows everything and raises an alert when drift appears.

```mermaid
flowchart LR
    S["Traffic simulator<br/>normal or drift"] -->|"POST /predict"| A["Hotel model API"]
    S -->|"true_label by request_id"| P[("PostgreSQL")]
    A -->|"booking + probability"| P
    P -->|"latest 500 predictions"| E["Evidently drift monitor"]
    E -->|"drift and performance reports"| P
    M["Prometheus"] -->|"scrape /metrics every 5s"| A
    G["Grafana dashboard + alerts"] --> M
    G --> P
```

## Run the demo

Requires Docker Desktop and the `.env` file described in [the API guide](model-api.md). From the repository root:

```sh
docker compose up -d --build
```

The first start trains the model, so wait a few minutes. Check that everything is up with `docker compose ps`. Then open:

| Service | Address | Notes |
| --- | --- | --- |
| Grafana dashboard | http://localhost:3000 | Opens on the hotel dashboard. Sign in as `admin` / `admin` (or `GRAFANA_ADMIN_PASSWORD`) to edit; viewing needs no login. |
| Prometheus | http://localhost:9090 | **Status → Targets** shows `hotel-api` as UP. |
| Booking form | http://localhost:8080 | Antonin's page; its predictions also appear on the dashboard. |

**1. Normal traffic.** The simulator starts in normal mode at 5 bookings per second. After about a minute, the dashboard shows **NORMAL** traffic, **STABLE** data, drifted features near 0–5%, and a live ROC AUC around 0.83. Take the first screenshot now.

**2. Turn on drift.**

```sh
# macOS / Linux
TRAFFIC_MODE=drift docker compose up -d traffic-simulator
```

```powershell
# Windows PowerShell
$env:TRAFFIC_MODE = "drift"; docker compose up -d traffic-simulator
```

An orange marker appears on the charts. Within about two minutes, drifted features climb past 30%, the status turns **DRIFT DETECTED**, and **Input drift detected** fires in the Alerts panel. ROC AUC falls toward 0.69 and **Model ROC AUC below 0.72** fires as well. Take the second screenshot.

**3. Back to normal.**

```sh
TRAFFIC_MODE=normal docker compose up -d traffic-simulator
```

```powershell
$env:TRAFFIC_MODE = "normal"; docker compose up -d traffic-simulator
```

As normal bookings replace the drifted ones in the 500-row window, the alerts resolve.

Stop everything with `docker compose down`. Do not add `-v` unless you want to delete the model registry, predictions and monitoring history.

## How the traffic is built

The model was tested on bookings arriving from 5 May 2017 onward, so none of them were used for training. [monitoring/data.py](../monitoring/data.py) splits that period into two halves with a fixed seed:

- **Reference half:** what Evidently compares live traffic against.
- **Traffic half:** what the simulator sends.

Both halves come from the same months, so normal traffic does not drift. Each request carries only the 22 documented booking fields. After a successful prediction, the simulator writes the booking's real outcome into `hotel_prediction_logs.true_label`, matched by the returned `request_id`. About 2% of requests are deliberately invalid (a date like 31 April, or no guests), so the error panels show realistic 422 responses.

**Drift scenario.** A travel-agency campaign brings more long-lead, non-refundable City Hotel bookings than the model is used to. Drift mode resamples real unseen bookings with those weights, then shifts the inputs: lead time ×1.8 + 30 days, nightly rate ×1.35 + €15, extra week nights, new source countries, more couples and small groups, room-only meals and group customers. The real outcomes are kept, so the drop in performance is measured honestly.

| Setting | Default | Meaning |
| --- | --- | --- |
| `TRAFFIC_MODE` | `normal` | `normal` or `drift` |
| `REQUESTS_PER_SECOND` | `5` | Sending rate |
| `INVALID_RATE` | `0.02` | Share of invalid bookings |
| `MONITOR_INTERVAL_SECONDS` | `15` | How often Evidently runs |
| `WINDOW_SIZE` | `500` | Latest predictions per report |

To send one fixed batch from your computer instead, with the API on port 8000: `python -m monitoring.traffic --api-url http://localhost:8000 --max-requests 500` (set `DATABASE_URL` to `postgresql://mlops:<password>@localhost:5432/mlops` and publish the PostgreSQL port first).

## How drift and performance are measured

Every 15 seconds, [monitoring/drift_monitor.py](../monitoring/drift_monitor.py) reads the latest 500 predictions once at least 300 exist.

- **Input drift:** Evidently's `DataDriftPreset` compares the 22 inputs with the reference half. It uses the normed Wasserstein distance for numbers and the Jensen-Shannon distance for categories. A feature drifts when its distance is above 0.1. The booking mix counts as drifted when at least 30% of features drift. Categories rarer than 1% of the reference (most countries and agents) are grouped as "other", so random rare values do not raise false alarms.
- **Performance:** Evidently's ROC AUC, accuracy, precision, recall and F1, on rows with a known outcome. Binary metrics use the API's rule: flag when the probability is above 0.45.

In local testing, normal windows showed 0–5% drifted features with ROC AUC 0.83–0.84. Drift windows showed 45–50% (lead time, rate, adults, week nights, customer type, country, meal, agent, hotel, segment) with ROC AUC 0.69.

Results are saved in PostgreSQL next to the API's table:

| Table | One row per | Main columns |
| --- | --- | --- |
| `hotel_drift_reports` | Evidently drift run | `window_rows`, `drifted_features`, `share_drifted`, `dataset_drift` |
| `hotel_feature_drift` | Feature per run | `feature`, `method`, `score`, `threshold`, `drifted` |
| `hotel_performance_reports` | Evidently performance run | `roc_auc`, `accuracy`, `precision`, `recall`, `f1`, `actual_cancel_rate`, `flagged_rate` |
| `hotel_traffic_events` | Simulator start | `mode`, `requests_per_second` |

```sh
docker compose exec postgres psql -U mlops -d mlops -c "SELECT created_at, drifted_features, share_drifted, dataset_drift FROM hotel_drift_reports ORDER BY created_at DESC LIMIT 5;"
```

## Dashboard and alerts as code

Everything Grafana shows is provisioned from the repository; nothing is clicked together by hand.

| File | Content |
| --- | --- |
| [prometheus.yml](../monitoring/prometheus/prometheus.yml) | Scrapes `api:8000/metrics` every 5 seconds |
| [datasources.yml](../monitoring/grafana/provisioning/datasources/datasources.yml) | Prometheus and PostgreSQL, using the `.env` credentials |
| [hotel-monitoring.json](../monitoring/grafana/dashboards/hotel-monitoring.json) | The dashboard |
| [alerts.yml](../monitoring/grafana/provisioning/alerting/alerts.yml) | Three alert rules |

**Dashboard sections**

- **Headline tiles:** traffic mode, Evidently drift status, share of drifted features, live ROC AUC, requests per second, p95 latency and error rate.
- **Model quality:** drift share over time with the 30% alert zone and traffic-mode markers; ROC AUC, F1, precision and recall against the offline test AUC of 0.804; the most drifted features in the latest report; predicted vs actual cancellation rates; and the live alert list.
- **API health:** request rate by status (scored, invalid, model error, database error) and p50/p95/p99 latency. It uses the existing `http_requests_total`, `http_errors_total` and `http_request_duration_seconds` metrics filtered to `path="/predict"`.
- **Latest predictions:** the 25 newest rows of `hotel_prediction_logs`, with each booking's probability gauge, follow-up flag and real outcome.

**Alerts**, evaluated every 10 seconds:

| Rule | Fires when | Source |
| --- | --- | --- |
| Input drift detected | Over 30% of features drift in the latest report | Evidently → PostgreSQL |
| Model ROC AUC below 0.72 | For 20 seconds | Evidently → PostgreSQL |
| Prediction API error rate above 5% | For 30 seconds | Prometheus |

Reports older than 5 minutes are ignored, so a stopped monitor cannot leave an alert firing. Alerts show on the dashboard and under **Alerting → Alert rules**. No email or Slack contact point is set up, because the demo is local.

## Tests

```sh
python -m pip install -r requirements-api.txt -r requirements-monitoring.txt pytest
python -m pytest tests/monitoring -v
```

The tests check four things:
- Every simulated booking passes the API's own request schema, and invalid ones are rejected.
- Drift mode really changes the booking mix.
- Evidently flags drift in drift traffic but not in normal traffic.
- The performance metrics match scikit-learn under the 0.45 rule.

The **Monitoring** GitHub Actions workflow runs these tests for each PR. It also starts the full Compose stack, checks Grafana's data sources, dashboard and alert rules, confirms normal traffic is stable, then switches to drift and waits for the drift alert to fire.
