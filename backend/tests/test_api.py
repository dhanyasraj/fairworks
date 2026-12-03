import os
os.environ["DISABLE_SQLALCHEMY_CEXT"] = "1"

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_platform_stats(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["models_initialized"] is True

    stats = client.get("/api/meta/platform-stats")
    assert stats.status_code == 200
    data = stats.json()
    assert "validated_model_metrics" in data
    assert data["validated_model_metrics"]["job_fraud_classifier"]["f1_score"] > 0.7


def test_fake_job_checker_scam_and_legit(client: TestClient):
    # Scam posting with multiple independent signals
    scam_res = client.post(
        "/api/jobs/analyze",
        json={
            "title": "Data Entry Operator",
            "company_name": "QuickEarn India",
            "recruiter_email": "hr.quickearn99@gmail.com",
            "salary_offered_lpa": 18.0,
            "application_url": "http://bit.ly/apply-now-fast",
            "description": (
                "URGENT HIRING!! Work from home data entry job! Earn daily Rs 4000 guaranteed. "
                "No interview required, instant joining today. Pay refundable registration fee of Rs 1499 "
                "via UPI for ID card and laptop kit. Send Aadhaar and PAN card on WhatsApp immediately!"
            ),
        },
    )
    assert scam_res.status_code == 200
    scam_data = scam_res.json()["analysis"]
    assert scam_data["risk_score"] >= 61
    assert scam_data["risk_category"] == "High Risk"
    assert len(scam_data["highlighted_phrases"]) >= 2
    assert len(scam_data["shap_explanations"]) >= 1
    assert "evidence_separation" in scam_data

    # Legitimate startup posting using gmail (single signal must NOT conclude fraud)
    legit_res = client.post(
        "/api/jobs/analyze",
        json={
            "title": "Software Engineer",
            "company_name": "FinLedger Solutions",
            "recruiter_email": "founders.finledger@gmail.com",
            "salary_offered_lpa": 11.5,
            "application_url": "https://finledgersolutions.in/careers",
            "description": (
                "Early-stage Bengaluru startup looking for a Software Engineer to build Python FastAPI services, "
                "write PostgreSQL migrations, participate in code reviews, and collaborate with product designers. "
                "3-round interview process including technical assignment. No fee is charged at any stage."
            ),
        },
    )
    assert legit_res.status_code == 200
    legit_data = legit_res.json()["analysis"]
    assert legit_data["risk_score"] <= 45
    assert legit_data["risk_category"] != "High Risk"


def test_salary_predictor_and_compare(client: TestClient):
    res = client.post(
        "/api/salary/predict",
        json={
            "role": "Software Engineer",
            "skills": ["Python", "SQL", "Docker", "AWS"],
            "years_experience": 4.0,
            "education": "Bachelors",
            "city": "Bengaluru",
            "employment_type": "Full-time",
            "industry": "IT & Software",
            "offered_ctc_lpa": 10.0,
        },
    )
    assert res.status_code == 200
    data = res.json()["prediction_result"]
    pred = data["prediction"]
    assert pred["min_expected_lpa"] <= pred["avg_expected_lpa"] <= pred["max_expected_lpa"]
    assert data["offer_evaluation"] is not None
    assert data["offer_evaluation"]["verdict"] in {"Below Market", "Fair Market", "Above Market"}
    assert len(data["skill_gap_intelligence"]) >= 1

    cmp_res = client.post(
        "/api/salary/compare",
        json={
            "scenario_a": {
                "role": "Software Engineer",
                "skills": ["Python", "SQL"],
                "years_experience": 3.0,
                "education": "Bachelors",
                "city": "Jaipur",
                "employment_type": "Full-time",
            },
            "scenario_b": {
                "role": "Software Engineer",
                "skills": ["Python", "SQL", "AWS", "Docker"],
                "years_experience": 3.0,
                "education": "Bachelors",
                "city": "Bengaluru",
                "employment_type": "Full-time",
            },
        },
    )
    assert cmp_res.status_code == 200
    assert "comparison" in cmp_res.json()["comparison_result"]


def test_gig_calculator_and_fairness(client: TestClient):
    gig_res = client.post(
        "/api/gig/calculate",
        json={
            "category": "Delivery",
            "city": "Bengaluru",
            "hours_per_week": 48,
            "experience_months": 12,
            "avg_daily_tasks": 18,
            "avg_earnings_per_task": 65,
            "working_days_per_week": 6,
            "fuel_weekly": 1100,
            "vehicle_maintenance_weekly": 300,
            "internet_mobile_weekly": 150,
            "platform_commission_pct": 18,
            "equipment_weekly": 100,
            "other_expenses_weekly": 100,
        },
    )
    assert gig_res.status_code == 200
    calc = gig_res.json()["calculation"]
    assert calc["gross_weekly_inr"] == pytest.approx(18 * 6 * 65)
    assert calc["net_weekly_inr"] < calc["gross_weekly_inr"]
    assert calc["fair_pay_indicator"]["is_estimate_only"] is True
    assert len(calc["what_if_projection"]) == 6

    fair_res = client.get("/api/fairness/report")
    assert fair_res.status_code == 200
    fair = fair_res.json()
    assert fair["original_model"]["overall_status"] in {"PASS", "WARNING", "FAIL"}
    assert "gender" in fair["original_model"]["dimensions"]
    assert "location_tier" in fair["mitigated_model"]["dimensions"]


def test_unified_dashboard_pdf_and_share_revocation(client: TestClient):
    # Register a user
    reg = client.post(
        "/api/auth/register",
        json={
            "email": "worker.test@example.com",
            "full_name": "Asha Rao",
            "password": "StrongPassword#123",
            "preferred_language": "kn",
            "consent_store_history": True,
        },
    )
    assert reg.status_code in (201, 409)
    if reg.status_code == 201:
        token = reg.json()["access_token"]
    else:
        login = client.post(
            "/api/auth/login",
            json={"email": "worker.test@example.com", "password": "StrongPassword#123"},
        )
        token = login.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}

    uni = client.post(
        "/api/dashboard/summary",
        headers=headers,
        json={
            "job": {
                "title": "Backend Engineer",
                "company_name": "Keka HR",
                "recruiter_email": "careers@keka.com",
                "description": "Hiring Backend Engineer in Hyderabad with Python, SQL, and Docker. Standard 3-round interview process.",
            },
            "include_fairness": False,
        },
    )
    assert uni.status_code == 200
    uni_data = uni.json()
    assert uni_data["unified_report"]["salary_intelligence"] is None  # Did not invent missing input
    share_token = uni_data["share_token"]
    history_id = uni_data["history_id"]

    # Share works & redacts recruiter email
    shared = client.get(f"/api/dashboard/share/{share_token}")
    assert shared.status_code == 200
    assert "careers@keka.com" not in str(shared.json())

    # Revoke share link
    rev = client.post(f"/api/dashboard/share/{history_id}/revoke", headers=headers)
    assert rev.status_code == 200
    after_rev = client.get(f"/api/dashboard/share/{share_token}")
    assert after_rev.status_code == 404

    # PDF generation
    pdf_res = client.post(
        "/api/reports/generate",
        json={
            "report_title": "Test Report",
            "user_summary": "Verification test",
            "job_analysis": uni_data["unified_report"]["job_safety"],
        },
    )
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content[:4] == b"%PDF"

    # Non-admin must receive 403 on admin routes
    forbidden = client.get("/api/admin/analytics", headers=headers)
    assert forbidden.status_code == 403

    # Admin login works
    admin_login = client.post(
        "/api/auth/login",
        json={"email": settings.DEFAULT_ADMIN_EMAIL, "password": settings.DEFAULT_ADMIN_PASSWORD},
    )
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}
    admin_stats = client.get("/api/admin/analytics", headers=admin_headers)
    assert admin_stats.status_code == 200
    assert admin_stats.json()["usage"]["unified_reports"] >= 1
