import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID

from src.database import Base


class Prediction(Base):
    """Wynik jednego pipeline'u dla jednego zapytania (także nieudany: status='error')."""

    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("request_id", "pipeline_type", name="uq_prediction_request_pipeline"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(String(64), nullable=False, index=True)
    image_hash = Column(String(64), nullable=False, index=True)
    pipeline_type = Column(String(64), nullable=False)  # identyfikator z rejestru ai-engine
    status = Column(String(16), nullable=False, default="ok")  # ok | error
    error_message = Column(Text, nullable=True)
    predicted_make = Column(String(64))
    predicted_model = Column(String(128))
    confidence = Column(Float)
    inference_time_ms = Column(Float)
    vram_model_mb = Column(Float, nullable=True)
    vram_overhead_mb = Column(Float, nullable=True)
    vram_usage_mb = Column(Float, nullable=True)  # model + narzut (szacowany szczyt)
    rank = Column(Integer, nullable=False, default=100)
    raw_output = Column(Text, nullable=True)
    parse_ok = Column(Boolean, nullable=True)
    options = Column(Text, nullable=True)  # JSON (np. fewshot_draw, użyte przykłady)
    bbox_coords = Column(Text, nullable=True)
    is_winner = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class Listing(Base):
    """Oferta (unikalna po URL), współdzielona między zapytaniami."""

    __tablename__ = "listings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source = Column(String(32), nullable=False)
    title = Column(String(256))
    price_pln = Column(Integer, nullable=True)
    year = Column(Integer, nullable=True)
    mileage_km = Column(Integer, nullable=True)
    fuel_type = Column(String(32), nullable=True)
    gearbox = Column(String(32), nullable=True)
    image_url = Column(Text, nullable=True)
    url = Column(Text, unique=True, nullable=False)
    scraped_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class RequestListing(Base):
    """Powiązanie zapytania z ofertą - to samo ogłoszenie może należeć do wielu zapytań."""

    __tablename__ = "request_listings"
    __table_args__ = (UniqueConstraint("request_id", "listing_id", name="uq_request_listing"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(64), nullable=False, index=True)
    listing_id = Column(
        UUID(as_uuid=True), ForeignKey("listings.id", ondelete="CASCADE"), nullable=False
    )
