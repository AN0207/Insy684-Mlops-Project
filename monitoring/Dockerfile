# One image for the traffic simulator and the Evidently drift monitor.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app

COPY requirements-monitoring.txt ./
RUN pip install --no-cache-dir -r requirements-monitoring.txt
COPY hotel_data.py ./
COPY data/raw/hotel_bookings.csv data/raw/hotel_bookings.csv
COPY monitoring/__init__.py monitoring/data.py monitoring/storage.py monitoring/traffic.py monitoring/drift_monitor.py monitoring/

CMD ["python", "-m", "monitoring.traffic"]
