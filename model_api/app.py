import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Literal
from uuid import UUID, uuid4

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from model_api.storage import Base, PredictionLog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    database_url: str
    tracking_uri: str
    model_version: str
    model_name: str = "hotel-cancellation"
    cors_origins: tuple[str, ...] = ()


Count = Annotated[int, Field(ge=0)]
Number = Annotated[float, Field(ge=0)]
Category = Annotated[str, Field(min_length=1, max_length=100)]
Month = Literal[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )
    hotel: Literal["Resort Hotel", "City Hotel"]
    lead_time: Count
    arrival_date_year: Annotated[int, Field(ge=1, le=9999)]
    arrival_date_month: Month
    arrival_date_day_of_month: Annotated[int, Field(ge=1, le=31)]
    stays_in_weekend_nights: Count
    stays_in_week_nights: Count
    adults: Count
    children: Annotated[Number, Field(multiple_of=1)] | None
    babies: Count
    meal: Category
    country: Category | None
    market_segment: Category
    is_repeated_guest: Annotated[int, Field(ge=0, le=1)]
    previous_cancellations: Count
    previous_bookings_not_canceled: Count
    reserved_room_type: Category
    deposit_type: Category
    agent: Annotated[Number, Field(multiple_of=1)] | None
    company: Annotated[Number, Field(multiple_of=1)] | None
    customer_type: Category
    adr: Number

    @model_validator(mode="after")
    def validate_booking(self):
        month = Month.__args__.index(self.arrival_date_month) + 1
        date(self.arrival_date_year, month, self.arrival_date_day_of_month)
        if self.adults + (self.children or 0) + self.babies == 0:
            raise ValueError("A booking must have at least one guest.")
        return self


class PredictionResponse(BaseModel):
    request_id: UUID
    cancellation_probability: float
    flag_for_follow_up: bool
    model_name: str
    model_version: str


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = Settings(
            database_url=os.environ["DATABASE_URL"],
            tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
            model_name=os.getenv("MODEL_NAME", "hotel-cancellation"),
            model_version=os.environ["MODEL_VERSION"],
            cors_origins=tuple(
                origin.strip()
                for origin in os.getenv("CORS_ORIGINS", "").split(",")
                if origin.strip()
            ),
        )
    database_url = make_url(settings.database_url)
    if database_url.get_backend_name() != "postgresql":
        raise ValueError("DATABASE_URL must use PostgreSQL.")
    database_url = database_url.set(drivername="postgresql+psycopg")
    if not settings.model_version.isdecimal() or int(settings.model_version) < 1:
        raise ValueError("MODEL_VERSION must be a numeric registered version.")

    @asynccontextmanager
    async def lifespan(app):
        engine = create_engine(
            database_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
        )
        try:
            mlflow.set_tracking_uri(settings.tracking_uri)
            model_uri = f"models:/{settings.model_name}/{settings.model_version}"
            model = mlflow.pyfunc.load_model(model_uri)
            Base.metadata.create_all(engine)
            app.state.engine = engine
            app.state.model = model
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Hotel cancellation prediction API", lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    registry = CollectorRegistry()
    requests = Counter(
        "http_requests_total",
        "HTTP requests",
        ["method", "path", "status"],
        registry=registry,
    )
    errors = Counter(
        "http_errors_total",
        "HTTP responses with status >= 400",
        ["method", "path", "status"],
        registry=registry,
    )
    duration = Histogram(
        "http_request_duration_seconds",
        "End-to-end HTTP request duration",
        ["method", "path"],
        registry=registry,
    )

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route else "__unmatched__"
            if path != "/metrics":
                labels = (request.method, path, str(status))
                requests.labels(*labels).inc()
                duration.labels(request.method, path).observe(
                    time.perf_counter() - started
                )
                if status >= 400:
                    errors.labels(*labels).inc()

    @app.get("/health")
    def health():
        try:
            with app.state.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except SQLAlchemyError:
            raise HTTPException(503, "Prediction database unavailable.") from None
        return {
            "status": "ok",
            "model_name": settings.model_name,
            "model_version": settings.model_version,
        }

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(
            generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest):
        booking = payload.model_dump()
        started = time.perf_counter()
        try:
            frame = pd.DataFrame([booking]).astype(
                dict.fromkeys(["children", "agent", "company", "adr"], "float64")
            )
            output = np.asarray(app.state.model.predict(frame))
            if output.shape != (1,):
                raise ValueError("Expected one cancellation probability.")
            probability = float(output[0])
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid cancellation probability.")
        except Exception:
            logger.exception("Model inference failed")
            raise HTTPException(500, "Model inference failed.") from None
        inference_ms = (time.perf_counter() - started) * 1000
        flag = probability > 0.45
        request_id = uuid4()
        try:
            with Session(app.state.engine) as session, session.begin():
                session.add(
                    PredictionLog(
                        request_id=request_id,
                        booking=booking,
                        cancellation_probability=probability,
                        flag_for_follow_up=flag,
                        model_name=settings.model_name,
                        model_version=settings.model_version,
                        inference_ms=inference_ms,
                    )
                )
        except SQLAlchemyError:
            logger.exception("Prediction could not be saved")
            raise HTTPException(
                503, "Prediction could not be saved. Please retry."
            ) from None
        return {
            "request_id": str(request_id),
            "cancellation_probability": probability,
            "flag_for_follow_up": flag,
            "model_name": settings.model_name,
            "model_version": settings.model_version,
        }

    return app
