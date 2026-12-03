import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user, get_optional_user
from app.db.database import get_db
from app.db.models import AnalysisHistory, User
from app.ml.registry import ml_registry
from app.routers.helpers import persist_history
from app.schemas import UnifiedDashboardRequest

router = APIRouter(prefix="/dashboard", tags=["Unified Dashboard"])


@router.post("/summary")
def unified_summary(
    payload: UnifiedDashboardRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    if not payload.job and not payload.salary and not payload.gig:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide inputs for at least one module (job description, salary profile, or gig earnings).",
        )

    job_res = None
    salary_res = None
    gig_res = None
    fairness_res = None
    modules_run: list[str] = []

    if payload.job:
        job_res = ml_registry.job_detector.analyze(
            description=payload.job.description,
            title=payload.job.title,
            company_name=payload.job.company_name,
            recruiter_email=payload.job.recruiter_email,
            salary_offered_lpa=payload.job.salary_offered_lpa,
            application_url=payload.job.application_url,
            recruiter_contact=payload.job.recruiter_contact,
        )
        modules_run.append("job_safety")

    if payload.salary:
        salary_res = ml_registry.salary_engine.predict(
            role=payload.salary.role,
            skills=payload.salary.skills,
            years_experience=payload.salary.years_experience,
            education=payload.salary.education,
            city=payload.salary.city,
            employment_type=payload.salary.employment_type,
            industry=payload.salary.industry,
            offered_ctc_lpa=payload.salary.offered_ctc_lpa,
        )
        modules_run.append("salary_intelligence")

    if payload.gig:
        gig_res = ml_registry.gig_calculator.calculate(
            category=payload.gig.category,
            city=payload.gig.city,
            hours_per_week=payload.gig.hours_per_week,
            experience_months=payload.gig.experience_months,
            avg_daily_tasks=payload.gig.avg_daily_tasks,
            avg_earnings_per_task=payload.gig.avg_earnings_per_task,
            working_days_per_week=payload.gig.working_days_per_week,
            fuel_weekly=payload.gig.fuel_weekly,
            vehicle_maintenance_weekly=payload.gig.vehicle_maintenance_weekly,
            internet_mobile_weekly=payload.gig.internet_mobile_weekly,
            platform_commission_pct=payload.gig.platform_commission_pct,
            equipment_weekly=payload.gig.equipment_weekly,
            other_expenses_weekly=payload.gig.other_expenses_weekly,
        )
        modules_run.append("gig_earnings")

    if payload.include_fairness:
        fairness_res = ml_registry.get_fairness_report()
        modules_run.append("fairness_report")

    unified_payload: dict[str, Any] = {
        "modules_executed": modules_run,
        "missing_modules_note": (
            "Modules without user-provided inputs are omitted rather than estimated from incomplete data."
        ),
        "job_safety": job_res,
        "salary_intelligence": salary_res,
        "gig_earnings": gig_res,
        "fairness_report": fairness_res,
    }

    title_parts = []
    if payload.job:
        title_parts.append(payload.job.title or payload.job.company_name or "Job Check")
    if payload.salary:
        title_parts.append(f"{payload.salary.role} ({payload.salary.city})")
    if payload.gig:
        title_parts.append(f"{payload.gig.category} ({payload.gig.city})")

    history_id = persist_history(
        db=db,
        user=user,
        module_type="unified",
        title="Unified Report: " + " | ".join(title_parts),
        input_summary={
            "modules_executed": modules_run,
            "job_title": payload.job.title if payload.job else None,
            "salary_role": payload.salary.role if payload.salary else None,
            "gig_category": payload.gig.category if payload.gig else None,
        },
        result=unified_payload,
        save_flag=payload.save_to_history,
    )

    share_token = None
    if history_id:
        row = db.query(AnalysisHistory).filter(AnalysisHistory.id == history_id).first()
        share_token = row.share_token if row else None

    return {
        "history_id": history_id,
        "share_token": share_token,
        "unified_report": unified_payload,
    }


@router.get("/share/{token}")
def get_shared_report(token: str, db: Session = Depends(get_db)):
    row = db.query(AnalysisHistory).filter(AnalysisHistory.share_token == token).first()
    if not row or row.share_revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Shared report not found or has been revoked by the owner.",
        )

    return {
        "module_type": row.module_type,
        "title": row.title,
        "created_at": row.created_at.isoformat(),
        "privacy_notice": "Sensitive personal details, recruiter emails, and phone numbers are redacted from shared links.",
        "result": json.loads(row.result_json),
    }


@router.post("/share/{history_id}/revoke")
def revoke_shared_report(
    history_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    row = (
        db.query(AnalysisHistory)
        .filter(AnalysisHistory.id == history_id, AnalysisHistory.user_id == user.id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    row.share_revoked = True
    db.commit()
    return {"id": row.id, "share_revoked": True, "message": "Share link has been permanently revoked."}
