"""SQLAlchemy ORM models for the 5 Infinity Physical AI database tables."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# --------------------------------------------------------------------------
# Table 1 – USERS
# --------------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    # Relationships
    sessions: Mapped[list["AuthSession"]] = relationship(
        "AuthSession", back_populates="user", cascade="all, delete-orphan"
    )
    patterns: Mapped[list["PatternRecord"]] = relationship(
        "PatternRecord", back_populates="user", cascade="all, delete-orphan"
    )


# --------------------------------------------------------------------------
# Table 2 – AUTH_SESSIONS
# --------------------------------------------------------------------------
class AuthSession(Base):
    __tablename__ = "auth_sessions"

    session_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.user_id"), nullable=False)
    access_token_jti: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    access_token_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    refresh_token_hash: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    refresh_token_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    is_revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="sessions")


# --------------------------------------------------------------------------
# Table 3 – PATTERNS
# --------------------------------------------------------------------------
class PatternRecord(Base):
    __tablename__ = "patterns"

    pattern_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.user_id"), nullable=False)
    pattern_name: Mapped[str] = mapped_column(String(150), nullable=False)
    waveform_type: Mapped[str] = mapped_column(String(30), nullable=False)
    freq_hz: Mapped[float] = mapped_column(Float, nullable=False)
    amp: Mapped[float] = mapped_column(Float, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    phase_rad: Mapped[float] = mapped_column(Float, nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    duty: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    freq_end_hz: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mod_freq_hz: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mod_depth: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    label: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="patterns")
    runs: Mapped[list["RunRecord"]] = relationship(
        "RunRecord", back_populates="pattern", cascade="all, delete-orphan"
    )


# --------------------------------------------------------------------------
# Table 4 – RUNS
# --------------------------------------------------------------------------
class RunRecord(Base):
    __tablename__ = "runs"

    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    pattern_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("patterns.pattern_id"), nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    sample_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    execution_status: Mapped[str] = mapped_column(String(30), nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    pattern: Mapped["PatternRecord"] = relationship("PatternRecord", back_populates="runs")
    sample_file: Mapped[Optional["DigitalSamplesStorage"]] = relationship(
        "DigitalSamplesStorage", back_populates="run", uselist=False, cascade="all, delete-orphan"
    )


# --------------------------------------------------------------------------
# Table 5 – DIGITAL_SAMPLES_STORAGE
# --------------------------------------------------------------------------
class DigitalSamplesStorage(Base):
    __tablename__ = "digital_samples_storage"

    file_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("runs.run_id"), nullable=False)
    storage_backend: Mapped[str] = mapped_column(String(30), default="local", nullable=False)
    file_path_uri: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    compression_codec: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    total_sample_points: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Relationships
    run: Mapped["RunRecord"] = relationship("RunRecord", back_populates="sample_file")
