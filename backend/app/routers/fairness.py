from fastapi import APIRouter, Query
from app.ml.registry import ml_registry

router = APIRouter(prefix="/fairness", tags=["Fairness Evaluation"])


@router.get("/report")
def get_fairness_report(
    mae_gap_warn: float = Query(default=0.25, ge=0.05, le=2.0),
    mae_gap_fail: float = Query(default=0.50, ge=0.10, le=4.0),
    parity_warn: float = Query(default=0.08, ge=0.01, le=0.5),
    parity_fail: float = Query(default=0.15, ge=0.02, le=0.8),
):
    return ml_registry.get_fairness_report(
        mae_gap_warn=mae_gap_warn,
        mae_gap_fail=mae_gap_fail,
        parity_warn=parity_warn,
        parity_fail=parity_fail,
    )
