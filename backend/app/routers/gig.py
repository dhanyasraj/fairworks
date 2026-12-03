from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_optional_user
from app.db.database import get_db
from app.db.models import AnalysisHistory, User
from app.ml.registry import ml_registry
from app.routers.helpers import persist_history
from app.schemas import GigCalculateRequest

router = APIRouter(prefix="/gig", tags=["Gig Earnings"])


@router.get("/benchmarks")
def list_gig_benchmarks():
    df = ml_registry.gig_calculator.benchmarks
    return {
        "is_estimate_only": True,
        "disclaimer": "Illustrative local hourly reference estimates — not a verified statutory minimum wage.",
        "benchmarks": df.to_dict(orient="records"),
    }


@router.post("/calculate")
def calculate_gig_earnings(
    payload: GigCalculateRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    result = ml_registry.gig_calculator.calculate(
        category=payload.category,
        city=payload.city,
        hours_per_week=payload.hours_per_week,
        experience_months=payload.experience_months,
        avg_daily_tasks=payload.avg_daily_tasks,
        avg_earnings_per_task=payload.avg_earnings_per_task,
        working_days_per_week=payload.working_days_per_week,
        fuel_weekly=payload.fuel_weekly,
        vehicle_maintenance_weekly=payload.vehicle_maintenance_weekly,
        internet_mobile_weekly=payload.internet_mobile_weekly,
        platform_commission_pct=payload.platform_commission_pct,
        equipment_weekly=payload.equipment_weekly,
        other_expenses_weekly=payload.other_expenses_weekly,
    )

    history_id = persist_history(
        db=db,
        user=user,
        module_type="gig_calc",
        title=f"{payload.category} in {payload.city} ({payload.hours_per_week:g} hrs/wk)",
        input_summary=payload.model_dump(),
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
        "calculation": result,
    }
