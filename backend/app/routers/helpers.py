import json
import secrets
from typing import Any, Optional

from sqlalchemy.orm import Session

from app.core.security import redact_sensitive_text
from app.db.models import AnalysisHistory, AuditLog, User


def sanitize_for_storage(obj: Any) -> Any:
    """Recursively redact recruiter emails and phone numbers before storing or sharing."""
    if isinstance(obj, str):
        return redact_sensitive_text(obj)
    if isinstance(obj, list):
        return [sanitize_for_storage(item) for item in obj]
    if isinstance(obj, dict):
        sanitized = {}
        for k, v in obj.items():
            if k in {"recruiter_email", "recruiter_contact", "email"} and isinstance(v, str) and v:
                sanitized[k] = redact_sensitive_text(v)
            else:
                sanitized[k] = sanitize_for_storage(v)
        return sanitized
    return obj


def persist_history(
    db: Session,
    user: Optional[User],
    module_type: str,
    title: str,
    input_summary: dict[str, Any],
    result: dict[str, Any],
    save_flag: bool = True,
) -> Optional[int]:
    """Store analysis in DB only if consent permits (logged-in consent or guest session)."""
    if not save_flag:
        return None
    if user is not None and not user.consent_store_history:
        return None

    clean_input = sanitize_for_storage(input_summary)
    clean_result = sanitize_for_storage(result)

    entry = AnalysisHistory(
        user_id=user.id if user else None,
        module_type=module_type,
        title=title[:250],
        input_summary_json=json.dumps(clean_input),
        result_json=json.dumps(clean_result),
        is_saved=False,
        share_token=secrets.token_urlsafe(18),
        share_revoked=False,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry.id


def write_audit_log(
    db: Session,
    actor_id: Optional[int],
    actor_role: str,
    action: str,
    target_type: str,
    target_id: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
) -> None:
    log = AuditLog(
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        target_type=target_type,
        target_id=target_id,
        details_json=json.dumps(details or {}),
    )
    db.add(log)
    db.commit()
