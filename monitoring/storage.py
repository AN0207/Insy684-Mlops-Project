"""PostgreSQL tables written by the traffic simulator and the drift monitor.

The API owns hotel_prediction_logs. Monitoring results live in separate
tables, as agreed in docs/model-api.md, so Grafana can read them directly.
"""

import os
import time
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    func,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class MonitoringBase(DeclarativeBase):
    pass


class TrafficEvent(MonitoringBase):
    """One row each time the simulator starts, so Grafana can mark mode changes."""

    __tablename__ = "hotel_traffic_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    mode: Mapped[str] = mapped_column(String(16))
    requests_per_second: Mapped[float] = mapped_column(Float)


class DriftReport(MonitoringBase):
    """Evidently data drift summary for one window of recent predictions."""

    __tablename__ = "hotel_drift_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_rows: Mapped[int] = mapped_column(Integer)
    drifted_features: Mapped[int] = mapped_column(Integer)
    total_features: Mapped[int] = mapped_column(Integer)
    share_drifted: Mapped[float] = mapped_column(Float)
    dataset_drift: Mapped[bool] = mapped_column(Boolean)


class FeatureDrift(MonitoringBase):
    """Evidently drift score for one feature in one report."""

    __tablename__ = "hotel_feature_drift"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_id: Mapped[int] = mapped_column(
        ForeignKey("hotel_drift_reports.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    feature: Mapped[str] = mapped_column(String(64))
    method: Mapped[str] = mapped_column(String(64))
    score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    drifted: Mapped[bool] = mapped_column(Boolean)


class PerformanceReport(MonitoringBase):
    """Evidently classification metrics on predictions with known outcomes."""

    __tablename__ = "hotel_performance_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    labeled_rows: Mapped[int] = mapped_column(Integer)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float] = mapped_column(Float)
    precision: Mapped[float] = mapped_column(Float)
    recall: Mapped[float] = mapped_column(Float)
    f1: Mapped[float] = mapped_column(Float)
    actual_cancel_rate: Mapped[float] = mapped_column(Float)
    flagged_rate: Mapped[float] = mapped_column(Float)
    mean_probability: Mapped[float] = mapped_column(Float)


def engine_from_env() -> Engine:
    """Create an engine from DATABASE_URL and make sure monitoring tables exist."""
    url = make_url(os.environ["DATABASE_URL"])
    if url.get_backend_name() != "postgresql":
        raise ValueError("DATABASE_URL must use PostgreSQL.")
    engine = create_engine(
        url.set(drivername="postgresql+psycopg"),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
    )
    # The simulator and monitor start together; retry if both create tables at once
    # or if the database is still starting.
    for attempt in range(30):
        try:
            MonitoringBase.metadata.create_all(engine)
            return engine
        except SQLAlchemyError:
            if attempt == 29:
                raise
            time.sleep(2)
    return engine
