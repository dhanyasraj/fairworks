import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import require_admin
from app.db.database import get_db
from app.db.models import (
    AnalysisHistory,
    ApiTelemetry,
    AuditLog,
    DatasetVersion,
    JobReport,
    ModelRegistry,
    User,
)
from app.ml.registry import ml_registry
from app.routers.helpers import write_audit_log
from app.schemas import AdminReportUpdateRequest

router = APIRouter(prefix="/admin", tags=["Admin Console"])

REQUIRED_SCHEMAS = {
    "job_fraud": {"title", "company_name", "description", "is_fraud"},
    "salary": {"role", "skills", "years_experience", "education", "city", "employment_type", "industry", "gender", "annual_ctc_lpa"},
}


@router.get("/analytics")
def admin_analytics(
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    job_checks = db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "job_check").count()
    salary_preds = db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "salary_predict").count()
    salary_compares = db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "salary_compare").count()
    gig_calcs = db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "gig_calc").count()
    unified_runs = db.query(AnalysisHistory).filter(AnalysisHistory.module_type == "unified").count()

    since_24h = datetime.now(timezone.utc) - timedelta(hours=24)
    dau = (
        db.query(func.count(func.distinct(AnalysisHistory.user_id)))
        .filter(AnalysisHistory.user_id.isnot(None), AnalysisHistory.created_at >= since_24h)
        .scalar()
        or 0
    )

    total_api_calls = db.query(ApiTelemetry).count()
    error_calls = db.query(ApiTelemetry).filter(ApiTelemetry.status_code >= 400).count()
    error_rate_pct = round((error_calls / total_api_calls) * 100.0, 2) if total_api_calls > 0 else 0.0

    # Repeat scam patterns from reported jobs
    reports = db.query(JobReport).all()
    tag_counts: dict[str, int] = {}
    for rep in reports:
        for t in (rep.pattern_tags or "").split(","):
            clean = t.strip()
            if clean:
                tag_counts[clean] = tag_counts.get(clean, 0) + 1

    top_patterns = [
        {"pattern": k, "count": v}
        for k, v in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    ]

    return {
        "usage": {
            "job_checks": job_checks,
            "salary_predictions": salary_preds,
            "salary_comparisons": salary_compares,
            "gig_calculations": gig_calcs,
            "unified_reports": unified_runs,
            "daily_active_authenticated_users": int(dau),
            "total_registered_users": db.query(User).count(),
            "total_api_requests": total_api_calls,
            "api_error_rate_pct": error_rate_pct,
        },
        "module_usage_breakdown": [
            {"module": "Fake Job Checker", "count": job_checks},
            {"module": "Salary Predictor", "count": salary_preds + salary_compares},
            {"module": "Gig Calculator", "count": gig_calcs},
            {"module": "Unified Dashboard", "count": unified_runs},
        ],
        "report_counts": {
            "total": len(reports),
            "under_investigation": sum(1 for r in reports if r.status == "under_investigation"),
            "verified": sum(1 for r in reports if r.status == "verified"),
            "rejected": sum(1 for r in reports if r.status == "rejected"),
        },
        "repeat_scam_patterns": top_patterns,
    }


@router.get("/reports")
def list_reported_jobs(
    status_filter: Optional[str] = None,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    q = db.query(JobReport)
    if status_filter:
        q = q.filter(JobReport.status == status_filter)
    rows = q.order_by(JobReport.created_at.desc()).limit(100).all()
    return {
        "reports": [
            {
                "id": r.id,
                "company_name": r.company_name,
                "job_title": r.job_title,
                "city": r.city,
                "risk_score": r.risk_score,
                "reason": r.reason,
                "pattern_tags": [t for t in r.pattern_tags.split(",") if t],
                "status": r.status,
                "admin_notes": r.admin_notes,
                "created_at": r.created_at.isoformat(),
                "reviewed_at": r.reviewed_at.isoformat() if r.reviewed_at else None,
            }
            for r in rows
        ]
    }


@router.patch("/reports/{report_id}")
def review_reported_job(
    report_id: int,
    payload: AdminReportUpdateRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    report = db.query(JobReport).filter(JobReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job report not found.")

    report.status = payload.status
    report.admin_notes = payload.admin_notes.strip()
    report.reviewed_at = datetime.now(timezone.utc)
    db.commit()

    write_audit_log(
        db=db,
        actor_id=admin.id,
        actor_role=admin.role,
        action="job_report_reviewed",
        target_type="job_report",
        target_id=str(report.id),
        details={"new_status": payload.status, "company_name": report.company_name},
    )

    return {"id": report.id, "status": report.status, "reviewed_at": report.reviewed_at.isoformat()}


@router.get("/models")
def get_models_and_datasets(
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    models = db.query(ModelRegistry).order_by(ModelRegistry.trained_at.desc()).all()
    datasets = db.query(DatasetVersion).order_by(DatasetVersion.created_at.desc()).all()
    return {
        "live_metrics": {
            "job_fraud_classifier": ml_registry.job_detector.metrics,
            "salary_regressor": ml_registry.salary_engine.metrics,
        },
        "model_registry": [
            {
                "id": m.id,
                "model_name": m.model_name,
                "version": m.version,
                "metrics": json.loads(m.metrics_json),
                "dataset_version": m.dataset_version,
                "dataset_source": m.dataset_source,
                "is_active": m.is_active,
                "trained_at": m.trained_at.isoformat(),
            }
            for m in models
        ],
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "module": d.module,
                "version": d.version,
                "row_count": d.row_count,
                "schema_valid": d.schema_valid,
                "source_note": d.source_note,
                "created_at": d.created_at.isoformat(),
            }
            for d in datasets
        ],
    }


@router.post("/datasets/upload")
async def upload_dataset(
    module: str = Form(...),
    source_note: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    if module not in REQUIRED_SCHEMAS:
        raise HTTPException(status_code=400, detail="Module must be 'job_fraud' or 'salary'.")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    content = await file.read()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest_path = settings.UPLOAD_DIR / f"{module}_{timestamp}.csv"
    dest_path.write_bytes(content)

    try:
        df = pd.read_csv(dest_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    missing_cols = REQUIRED_SCHEMAS[module] - set(df.columns)
    schema_valid = len(missing_cols) == 0 and len(df) >= 20

    if not schema_valid:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"Schema validation failed. Missing columns: {sorted(missing_cols)}. Minimum 20 rows required.",
        )

    existing_count = db.query(DatasetVersion).filter(DatasetVersion.module == module).count()
    version = f"v1.{existing_count + 1}"

    ds = DatasetVersion(
        name=Path(file.filename).name,
        module=module,
        version=version,
        row_count=int(len(df)),
        schema_valid=True,
        source_note=source_note.strip()[:250],
        file_path=str(dest_path),
        uploaded_by=admin.id,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    write_audit_log(
        db=db,
        actor_id=admin.id,
        actor_role=admin.role,
        action="dataset_uploaded",
        target_type="dataset",
        target_id=str(ds.id),
        details={"module": module, "version": version, "row_count": ds.row_count},
    )

    return {
        "id": ds.id,
        "module": ds.module,
        "version": ds.version,
        "row_count": ds.row_count,
        "schema_valid": ds.schema_valid,
    }


@router.post("/models/retrain")
def retrain_model(
    module: str = Form(...),
    dataset_id: Optional[int] = Form(default=None),
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    if module not in {"job_fraud", "salary"}:
        raise HTTPException(status_code=400, detail="Module must be 'job_fraud' or 'salary'.")

    csv_path = ml_registry.dataset_paths[module]
    dataset_version = "v1.0"
    dataset_source = "Default Reference Dataset"

    if dataset_id is not None:
        ds = db.query(DatasetVersion).filter(DatasetVersion.id == dataset_id, DatasetVersion.module == module).first()
        if not ds:
            raise HTTPException(status_code=404, detail="Dataset version not found for this module.")
        csv_path = Path(ds.file_path)
        dataset_version = ds.version
        dataset_source = ds.source_note

    if module == "job_fraud":
        metrics = ml_registry.job_detector.train(csv_path, dataset_version=dataset_version)
        model_name = "job_fraud_classifier"
    else:
        metrics = ml_registry.salary_engine.train(csv_path, dataset_version=dataset_version)
        model_name = "salary_regressor"

    db.query(ModelRegistry).filter(ModelRegistry.model_name == model_name).update({"is_active": False})
    reg = ModelRegistry(
        model_name=model_name,
        version=metrics["version"],
        metrics_json=json.dumps(metrics),
        dataset_version=dataset_version,
        dataset_source=dataset_source,
        is_active=True,
    )
    db.add(reg)
    db.commit()

    write_audit_log(
        db=db,
        actor_id=admin.id,
        actor_role=admin.role,
        action="model_retrained",
        target_type="model",
        target_id=model_name,
        details={"version": metrics["version"], "dataset_version": dataset_version},
    )

    return {"retrained": True, "model_name": model_name, "metrics": metrics}


@router.get("/audit-logs")
def get_audit_logs(
    limit: int = 50,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    logs = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(min(limit, 200)).all()
    return {
        "logs": [
            {
                "id": l.id,
                "actor_id": l.actor_id,
                "actor_role": l.actor_role,
                "action": l.action,
                "target_type": l.target_type,
                "target_id": l.target_id,
                "details": json.loads(l.details_json),
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ]
    }
