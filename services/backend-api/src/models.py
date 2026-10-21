import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from src.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(String(64), nullable=False, index=True)
    image_hash = Column(String(64), nullable=False, index=True)
    pipeline_type = Column(String(32), nullable=False)
    predicted_make = Column(String(64))
    predicted_model = Column(String(128))
    confidence = Column(Float)
    inference_time_ms = Column(Float)
    vram_usage_mb = Column(Float)
    iou_score = Column(Float, nullable=True)
    bbox_coords = Column(Text, nullable=True)
    is_winner = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    listings = relationship("Listing", back_populates="prediction")


class Listing(Base):
    __tablename__ = "listings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prediction_id = Column(UUID(as_uuid=True), ForeignKey("predictions.id"))
    source = Column(String(32), nullable=False)
    title = Column(String(256))
    price_pln = Column(Integer)
    year = Column(Integer, nullable=True)
    mileage_km = Column(Integer, nullable=True)
    fuel_type = Column(String(32), nullable=True)
    url = Column(Text, unique=True)
    scraped_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    prediction = relationship("Prediction", back_populates="listings")


class ResearchMetric(Base):
    __tablename__ = "research_metrics"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    test_batch_id = Column(String(64), nullable=False)
    pipeline_type = Column(String(32), nullable=False)
    model_name = Column(String(64))
    accuracy = Column(Float)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    avg_inference_time_ms = Column(Float)
    peak_vram_mb = Column(Float)
    avg_iou = Column(Float, nullable=True)
    total_images = Column(Integer)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
