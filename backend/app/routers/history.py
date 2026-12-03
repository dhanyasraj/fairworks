import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user, get_optional_user
from app.db.database import get_db
from app.db.models import AnalysisHistory, User

router = APIRouter(prefix="/history", tags=["User History"])


@router.get("")
def list_history(
    module_type: Optional[str] = Query(default=None),
    saved_only: bool = Query(default=False),
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    if not user:
        return {
            "authenticated": False,
            "items": [],
            "message": "Sign in to sync and manage persistent analysis history across sessions.",
        }

    q = db.query(AnalysisHistory).filter(AnalysisHistory.user_id == user.id)
    if module_type:
        q = q.filter(AnalysisHistory.module_type == module_type)
    if saved_only:
        q = q.filter(AnalysisHistory.is_saved.is_(True))

    rows = q.order_by(AnalysisHistory.created_at.desc()).limit(limit).all()
    items = [
        {
            "id": r.id,
            "module_type": r.module_type,
            "title": r.title,
            "is_saved": r.is_saved,
            "share_token": None if r.share_revoked else r.share_token,
            "share_revoked": r.share_revoked,
            "input_summary": json.loads(r.input_summary_json),
            "result": json.loads(r.result_json),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
    return {"authenticated": True, "items": items}


@router.patch("/{history_id}/save")
def toggle_save_history(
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
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="History record not found.")

    row.is_saved = not row.is_saved
    db.commit()
    return {"id": row.id, "is_saved": row.is_saved}


@router.delete("/{history_id}")
def delete_history_item(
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
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="History record not found.")

    db.delete(row)
    db.commit()
    return {"deleted": True, "id": history_id}
