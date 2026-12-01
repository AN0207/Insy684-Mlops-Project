from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    Integer,
    String,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "hotel_prediction_logs"
    __table_args__ = (
        CheckConstraint(
            "cancellation_probability >= 0 AND cancellation_probability <= 1"
        ),
        CheckConstraint("true_label IN (0, 1)"),
    )

    request_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    booking: Mapped[dict] = mapped_column(JSONB)
    cancellation_probability: Mapped[float] = mapped_column(Float)
    flag_for_follow_up: Mapped[bool] = mapped_column(Boolean)
    true_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_name: Mapped[str] = mapped_column(String(255))
    model_version: Mapped[str] = mapped_column(String(64))
    inference_ms: Mapped[float] = mapped_column(Float)
