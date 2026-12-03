# Frontend and core stack — Antonin

## Run on a Windows computer (PowerShell)

1. Install Docker Desktop and Git if needed. Start Docker Desktop and wait for its engine to be ready.
2. In PowerShell, clone the repository (skip cloning if you already have it):
   ```powershell
   git clone https://github.com/LoganJiangCa/Insy684-Mlops-Project.git
   cd Insy684-Mlops-Project
   git fetch origin
   git switch feature/prediction-frontend
   git pull --ff-only
   ```
3. Copy the example configuration if you do not already have a local .env:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   Replace the placeholder password in both POSTGRES_PASSWORD and DATABASE_URL with the same local password (letters/numbers are easiest; URL-encode special characters). Never commit .env. If an existing PostgreSQL volume has a different password, use its existing credentials rather than deleting it. The default Compose file automatically passes the exact verified model version from training to the API; the MODEL_VERSION value in .env is only needed for the standalone API compose file.
4. Start all available core services:
   ```powershell
   docker compose up -d --build
   docker compose logs -f training
   ```
   Training takes time. Wait for the verified model line and the sample probability; Ctrl+C exits the log viewer, not the services. Training is a one-shot job and should exit with code 0. The API waits for training, MLflow and PostgreSQL; the frontend waits for the API health check.
5. Check status with `docker compose ps -a`. Visit http://localhost:8080 and click Predict cancellation. The sample should display 12.6% (Linux reference model), with no follow-up required. Retraining can yield slightly different numbers on another platform. Check the actual returned model version and request ID rather than treating a reference as a hardcoded result. Change the arrival date to February 30 to verify validation. Reset the sample.
6. Verify the DB row (request ID should match the browser):
   ```powershell
   docker compose exec postgres psql -U mlops -d mlops -c "SELECT request_id, cancellation_probability, flag_for_follow_up, model_version FROM hotel_prediction_logs ORDER BY created_at DESC LIMIT 1;"
   ```
7. Stop with `docker compose down` (do not use -v; volumes persist).

## Design and integration

The static, dependency-free frontend uses semantic form controls, a shared JSON sample, client-side validation and API errors. Nginx serves the assets and proxies /predict and /health to api:8000 on the Compose network. Browser requests remain same-origin. No predicted value is hardcoded. Run `node --test frontend/booking.test.js` using Node 22. The frontend CI workflow also builds the image and tests the live proxy, database and API in the core stack.

The default Compose file keeps the existing services and volumes, adds a model-version handoff and a frontend service. It trains on startup, so restarting from down can register a new version. Use the existing standalone Compose files if you need to pin a previously registered model independently.

## Team handoff — remaining integration

- Logan: add the frontend image to the existing publish workflow with repository root context and Dockerfile frontend/Dockerfile. Existing training and API CI are unchanged.
- Dario: the same-origin proxy calls the existing POST /predict and GET /health contract; no API changes are necessary.
- Asad: add simulator, Evidently, Prometheus and Grafana services and required volumes to the default docker-compose.yml once those components exist. Use api:8000, postgres:5432 and the existing DATABASE_URL inside Compose; depend on api health / postgres health. Prometheus scrapes api:8000/metrics. Mount dashboard and datasource provisioning, use postgres and Prometheus service names, and expose Grafana on a local port such as 3000. Do not change the 22-field request or API metric names. Configure simulator to start in normal mode, with an explicit drift switch. Verify default startup, normal traffic, drift alert and the two required screenshots. The monitoring implementation is not yet present on the traffic-simulator branch; these are integration requirements, not a claim that monitoring already runs.
- Team: review the PR, wait for green CI, then merge. Do not merge until the full integration checks are complete. Antonin still needs to personally review a teammate's open PR if the course requires individually attributed review.
