import os as _os
_os.environ.setdefault("DISABLE_SQLALCHEMY_CEXT", "1")

from contextlib import asynccontextmanager
import json
import time

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import hash_password
from app.db.database import Base, SessionLocal, engine, get_db
from app.db.models import AnalysisHistory, ApiTelemetry, DatasetVersion, ModelRegistry, User
from app.ml.datasets import DATASET_LAST_UPDATED, DATASET_SOURCE_LABEL
from app.ml.registry import ml_registry
from app.routers import admin, auth, dashboard, fairness, gig, history, jobs, reports, salary


def _bootstrap_system() -> None:
    Base.metadata.create_all(bind=engine)
    ml_registry.initialize()

    db = SessionLocal()
    try:
        # Ensure bootstrap admin account exists
        admin_user = db.query(User).filter(User.email == settings.DEFAULT_ADMIN_EMAIL).first()
        if not admin_user:
            admin_user = User(
                email=settings.DEFAULT_ADMIN_EMAIL,
                full_name="FairWork Administrator",
                password_hash=hash_password(settings.DEFAULT_ADMIN_PASSWORD),
                role="admin",
                preferred_language="en",
                consent_store_history=True,
            )
            db.add(admin_user)
            db.commit()

        # Register initial dataset versions & trained model metadata if empty
        if db.query(DatasetVersion).count() == 0:
            import pandas as pd

            for mod, path_key, name in [
                ("job_fraud", "job_fraud", "job_postings_reference.csv"),
                ("salary", "salary", "india_salary_reference.csv"),
                ("gig_benchmarks", "gig", "gig_benchmarks_india.csv"),
            ]:
                p = ml_registry.dataset_paths[path_key]
                rows = len(pd.read_csv(p))
                db.add(
                    DatasetVersion(
                        name=name,
                        module=mod,
                        version="v1.0",
                        row_count=rows,
                        schema_valid=True,
                        source_note=f"{DATASET_SOURCE_LABEL} (Updated {DATASET_LAST_UPDATED})",
                        file_path=str(p),
                    )
                )
            db.commit()

        if db.query(ModelRegistry).count() == 0:
            db.add(
                ModelRegistry(
                    model_name="job_fraud_classifier",
                    version=ml_registry.job_detector.metrics["version"],
                    metrics_json=json.dumps(ml_registry.job_detector.metrics),
                    dataset_version="v1.0",
                    dataset_source=DATASET_SOURCE_LABEL,
                    is_active=True,
                )
            )
            db.add(
                ModelRegistry(
                    model_name="salary_regressor",
                    version=ml_registry.salary_engine.metrics["version"],
                    metrics_json=json.dumps(ml_registry.salary_engine.metrics),
                    dataset_version="v1.0",
                    dataset_source=DATASET_SOURCE_LABEL,
                    is_active=True,
                )
            )
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _bootstrap_system()
    yield


app = FastAPI(
    title="FairWork AI API",
    version=settings.APP_VERSION,
    description="AI-Powered Job Scam Detection, Salary Intelligence, Gig Worker Earnings & Fairness Platform (India).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def record_api_telemetry(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    if request.url.path.startswith("/api") and not request.url.path.startswith("/api/health"):
        db = SessionLocal()
        try:
            db.add(
                ApiTelemetry(
                    endpoint=request.url.path[:120],
                    method=request.method,
                    status_code=response.status_code,
                    latency_ms=elapsed_ms,
                )
            )
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

    return response


@app.get(f"{settings.API_PREFIX}/health", tags=["Health"])
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "models_initialized": ml_registry.initialized,
    }


@app.get(f"{settings.API_PREFIX}/meta/platform-stats", tags=["Platform Metadata"])
def get_platform_stats(db: Session = Depends(get_db)):
    """Strictly factual platform counts and held-out validation metrics (no fabricated numbers)."""
    total_analyses = db.query(AnalysisHistory).count()
    job_metrics = ml_registry.job_detector.metrics if ml_registry.job_detector else {}
    salary_metrics = ml_registry.salary_engine.metrics if ml_registry.salary_engine else {}

    return {
        "data_integrity_notice": "All figures below come directly from live database counts and held-out validation splits on the active reference datasets.",
        "live_database_counts": {
            "total_analyses_run": total_analyses,
            "job_checks_run": db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "job_check").count(),
            "salary_predictions_run": db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "salary_predict").count(),
            "gig_calculations_run": db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "gig_calc").count(),
        },
        "validated_model_metrics": {
            "job_fraud_classifier": {
                "algorithm": job_metrics.get("algorithm"),
                "version": job_metrics.get("version"),
                "test_samples": job_metrics.get("test_size"),
                "f1_score": job_metrics.get("f1_score"),
                "accuracy": job_metrics.get("accuracy"),
            },
            "salary_regressor": {
                "algorithm": salary_metrics.get("algorithm"),
                "version": salary_metrics.get("version"),
                "test_samples": salary_metrics.get("test_size"),
                "mae_lpa": salary_metrics.get("mae_lpa"),
                "r2_score": salary_metrics.get("r2_score"),
            },
        },
        "dataset_source": DATASET_SOURCE_LABEL,
        "dataset_last_updated": DATASET_LAST_UPDATED,
    }


app.include_router(auth.router, prefix=settings.API_PREFIX)
app.include_router(jobs.router, prefix=settings.API_PREFIX)
app.include_router(salary.router, prefix=settings.API_PREFIX)
app.include_router(gig.router, prefix=settings.API_PREFIX)
app.include_router(fairness.router, prefix=settings.API_PREFIX)
app.include_router(dashboard.router, prefix=settings.API_PREFIX)
app.include_router(reports.router, prefix=settings.API_PREFIX)
app.include_router(history.router, prefix=settings.API_PREFIX)
app.include_router(admin.router, prefix=settings.API_PREFIX)
