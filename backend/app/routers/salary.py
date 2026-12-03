from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_optional_user
from app.db.database import get_db
from app.db.models import AnalysisHistory, User
from app.ml.datasets import INDIAN_CITIES, ROLE_CONFIG
from app.ml.registry import ml_registry
from app.routers.helpers import persist_history
from app.schemas import SalaryCompareRequest, SalaryPredictRequest

router = APIRouter(prefix="/salary", tags=["Salary Intelligence"])


@router.get("/options")
def get_salary_options():
    return {
        "roles": list(ROLE_CONFIG.keys()),
        "role_skills": {role: cfg["core_skills"] for role, cfg in ROLE_CONFIG.items()},
        "cities": list(INDIAN_CITIES.keys()),
        "education_levels": ["Diploma", "Bachelors", "Masters", "PhD"],
        "employment_types": ["Full-time", "Contract", "Part-time", "Internship"],
        "industries": [
            "IT & Software",
            "FinTech",
            "E-Commerce",
            "Consulting",
            "Healthcare",
            "Manufacturing",
            "EdTech",
            "Logistics",
        ],
    }


@router.post("/predict")
def predict_salary(
    payload: SalaryPredictRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    result = ml_registry.salary_engine.predict(
        role=payload.role,
        skills=payload.skills,
        years_experience=payload.years_experience,
        education=payload.education,
        city=payload.city,
        employment_type=payload.employment_type,
        industry=payload.industry,
        offered_ctc_lpa=payload.offered_ctc_lpa,
    )

    history_id = persist_history(
        db=db,
        user=user,
        module_type="salary_predict",
        title=f"{payload.role} in {payload.city} ({payload.years_experience:g} yrs)",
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
        "prediction_result": result,
    }


@router.post("/compare")
def compare_salaries(
    payload: SalaryCompareRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    a_dict = payload.scenario_a.model_dump(exclude={"save_to_history"})
    b_dict = payload.scenario_b.model_dump(exclude={"save_to_history"})
    result = ml_registry.salary_engine.compare_scenarios(a_dict, b_dict)

    history_id = persist_history(
        db=db,
        user=user,
        module_type="salary_compare",
        title=f"Compare: {payload.scenario_a.role} ({payload.scenario_a.city}) vs {payload.scenario_b.role} ({payload.scenario_b.city})",
        input_summary={"scenario_a": a_dict, "scenario_b": b_dict},
        result=result,
        save_flag=payload.save_to_history,
    )

    return {
        "history_id": history_id,
        "comparison_result": result,
    }
