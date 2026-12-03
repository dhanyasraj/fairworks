from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.db.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(150), nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), default="user", nullable=False, index=True)  # "user" | "admin"
    preferred_language = Column(String(8), default="en", nullable=False)
    consent_store_history = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    analyses = relationship("AnalysisHistory", back_populates="user", cascade="all, delete-orphan")


class AnalysisHistory(Base):
    __tablename__ = "analysis_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    module_type = Column(String(40), nullable=False, index=True)  # job_check | salary_predict | salary_compare | gig_calc | unified
    title = Column(String(255), nullable=False)
    input_summary_json = Column(Text, nullable=False)  # Sanitized / redacted for privacy
    result_json = Column(Text, nullable=False)
    is_saved = Column(Boolean, default=False, nullable=False, index=True)
    share_token = Column(String(96), unique=True, nullable=True, index=True)
    share_revoked = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="analyses")

    __table_args__ = (
        Index("ix_history_user_module_created", "user_id", "module_type", "created_at"),
    )


class JobReport(Base):
    __tablename__ = "job_reports"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    company_name = Column(String(200), nullable=False, index=True)
    job_title = Column(String(200), nullable=False)
    city = Column(String(100), nullable=True)
    risk_score = Column(Float, nullable=True)
    reason = Column(Text, nullable=False)
    pattern_tags = Column(String(400), nullable=False, default="")
    status = Column(String(40), default="under_investigation", nullable=False, index=True)  # under_investigation | verified | rejected
    admin_notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    reviewed_at = Column(DateTime(timezone=True), nullable=True)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(80), nullable=False, index=True)  # job_fraud_classifier | salary_regressor
    version = Column(String(40), nullable=False)
    metrics_json = Column(Text, nullable=False)
    dataset_version = Column(String(64), nullable=False)
    dataset_source = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    trained_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    module = Column(String(40), nullable=False, index=True)  # job_fraud | salary | gig_benchmarks
    version = Column(String(40), nullable=False)
    row_count = Column(Integer, nullable=False)
    schema_valid = Column(Boolean, default=True, nullable=False)
    source_note = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    uploaded_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    actor_id = Column(Integer, nullable=True, index=True)
    actor_role = Column(String(32), nullable=False)
    action = Column(String(100), nullable=False, index=True)
    target_type = Column(String(60), nullable=False)
    target_id = Column(String(64), nullable=True)
    details_json = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class ApiTelemetry(Base):
    __tablename__ = "api_telemetry"

    id = Column(Integer, primary_key=True, index=True)
    endpoint = Column(String(120), nullable=False, index=True)
    method = Column(String(12), nullable=False)
    status_code = Column(Integer, nullable=False, index=True)
    latency_ms = Column(Float, nullable=False)
    user_id = Column(Integer, nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
