from typing import Optional
from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.security import get_optional_user
from app.db.database import get_db
from app.db.models import AnalysisHistory, JobReport, User
from app.ml.registry import ml_registry
from app.routers.helpers import persist_history, write_audit_log
from app.schemas import JobAnalyzeRequest, JobReportRequest

router = APIRouter(prefix="/jobs", tags=["Fake Job Detection"])


@router.post("/analyze")
def analyze_job(
    payload: JobAnalyzeRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    result = ml_registry.job_detector.analyze(
        description=payload.description,
        title=payload.title,
        company_name=payload.company_name,
        recruiter_email=payload.recruiter_email,
        salary_offered_lpa=payload.salary_offered_lpa,
        application_url=payload.application_url,
        recruiter_contact=payload.recruiter_contact,
    )

    title_label = payload.title.strip() or payload.company_name.strip() or "Job Posting Check"
    history_id = persist_history(
        db=db,
        user=user,
        module_type="job_check",
        title=f"{title_label} ({result['risk_category']})",
        input_summary={
            "title": payload.title,
            "company_name": payload.company_name,
            "recruiter_email": payload.recruiter_email,
            "salary_offered_lpa": payload.salary_offered_lpa,
            "application_url": payload.application_url,
            "description_excerpt": payload.description[:300],
        },
        result=result,
        save_flag=payload.save_to_history,
    )

    share_token = None
    if history_id:
        row = db.query(AnalysisHistory).filter(AnalysisHistory.id == history_id).first()
        share_token = row.share_token if row else None

    return {
        "history_id": history_id,
        "share_token": share_token,
        "analysis": result,
    }


@router.post("/report", status_code=status.HTTP_201_CREATED)
def report_job(
    payload: JobReportRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    report = JobReport(
        user_id=user.id if user else None,
        company_name=payload.company_name.strip(),
        job_title=payload.job_title.strip(),
        city=payload.city.strip() or None,
        risk_score=payload.risk_score,
        reason=payload.reason.strip(),
        pattern_tags=",".join(t.strip() for t in payload.pattern_tags if t.strip()),
        status="under_investigation",
    )
    db.add(report)
    db.commit()
    db.refresh(report)

    write_audit_log(
        db=db,
        actor_id=user.id if user else None,
        actor_role=user.role if user else "guest",
        action="job_report_submitted",
        target_type="job_report",
        target_id=str(report.id),
        details={"company_name": report.company_name, "risk_score": report.risk_score},
    )

    return {
        "id": report.id,
        "status": report.status,
        "message": "Thank you. Your report has been logged for review by FairWork AI administrators.",
    }
