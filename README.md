# insy684-mlops-project

## Model API (Dario)

Loads the registered digits model, serves `POST /predict`, saves predictions to
PostgreSQL, and exposes `/metrics`. See [setup](docs/model-api.md).

## Planned Architecture

```mermaid
flowchart LR
    User[User] -->|Enters data| Frontend[Web frontend]
    Frontend -->|Sends input| API[Model API]
    API -->|Returns prediction| Frontend
    Frontend -->|Displays result| User
    Data[Training data] -->|Feeds| Train[Prefect training flow]
    Train -->|Logs parameters and metrics| Tracking[MLflow Tracking]
    Train -->|Registers selected model| Registry[MLflow Model Registry]
    API -->|Loads registered model| Registry
```

## Planned Monitoring

```mermaid
flowchart TD
    Sim[Traffic simulator] -->|Sends normal or drifted inputs| API[Model API]
    API -->|Logs inputs and predictions| DB[PostgreSQL]
    Sim -->|Stores known labels for test requests| DB
    Evidently -->|Reads logged data and writes drift and performance metrics| DB
    Prom[Prometheus] -->|Scrapes request count, latency and errors| API
    Grafana[Grafana dashboards and alerts] -->|Queries API metrics| Prom
    Grafana -->|Queries drift and model performance| DB
```

## Team Responsibilities

Our INSY 684 project builds on the [INSY 674 hotel booking cancellation model](https://github.com/LoganJiangCa/Hotel-Cancellation-Prediction). The check-in API above serves the digits demo. The assignments below cover the move to hotel bookings.

**First milestone:** A hotel employee loads a sample booking in the browser and clicks **Predict**. The page shows the same cancellation probability that Logan gets locally for that booking, and Dario can find the prediction in PostgreSQL.

### Logan Jiang — Model training, MLflow, and CI/CD

- **Goal:** Give the team a reproducible hotel cancellation model that the API can load from MLflow.
- **First deliverable:** Share one example booking with the raw input fields and its cancellation probability from the INSY 674 model. Dario, Antonin, and Asad will use the same example.
- **Final deliverables:** A Prefect training flow, MLflow runs with parameters and metrics, the registered hotel model with its preprocessing, and training tests. Configure GitHub Actions to run lint and tests on PRs and publish Docker images to GitHub Container Registry on merge to `main`.
- **Feature branch:** `feature/mlflow-tracking`

### Dario Guo — Prediction API and database logging

- **Goal:** Let the frontend and simulator submit a booking and receive its cancellation probability.
- **First deliverable:** Turn Logan’s sample into an example JSON request and response for `POST /predict`. Share it with Antonin and Asad so they can start integrating.
- **Final deliverables:** A FastAPI endpoint that validates booking fields, loads the registered model, and logs predictions to PostgreSQL. Expose request counts, latency, and errors at `/metrics`. Add an integration test that sends a booking and verifies both the response and the saved record.
- **Feature branch:** `feature/model-api`

### Antonin Laferrière-Mailfait — Prediction webpage and Docker Compose

- **Goal:** Give hotel staff a simple way to check a booking and let a teammate start the full application locally.
- **First deliverable:** A screenshot of a booking form with **Load example** and **Predict** buttons and a readable result. Use Dario’s example response while the API is being connected.
- **Final deliverables:** A frontend container that calls the model API and shows the probability or an input error. Provide a `docker-compose.yml` for the full stack and document how to start and stop it in this README.
- **Feature branch:** `feature/prediction-frontend`

### Asad Nadeem — Traffic simulation, monitoring, and alerts

- **Goal:** Show how booking patterns and model performance change as new requests arrive.
- **First deliverable:** A script that sends held-out bookings to the API in Dario’s request format. Include a normal mode and a drift mode with a higher share of bookings made far in advance.
- **Final deliverables:** Use Evidently to measure drift and model performance against known outcomes, and save the results to PostgreSQL. Configure Prometheus to collect API metrics and Grafana to display them alongside drift and performance. Commit the dashboard and alert configuration, and add screenshots of normal traffic and the alert after drift is introduced to this README.
- **Feature branch:** `feature/traffic-simulator`

### Team workflow

Post your expected first-deliverable date and anything you need from a teammate in the group chat. Open a PR for your change, describe how you tested it, and review at least one teammate’s PR with a specific comment.
