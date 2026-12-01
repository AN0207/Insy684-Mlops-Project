FROM python:3.12-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1

COPY requirements-model.txt requirements-training.txt ./
RUN pip install --no-cache-dir -r requirements-training.txt
COPY hotel_data.py hotel_models.py hotel_training_flow.py ./
COPY data/raw/hotel_bookings.csv data/raw/hotel_bookings.csv

CMD ["python", "hotel_training_flow.py"]
