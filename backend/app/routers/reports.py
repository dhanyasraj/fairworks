from fastapi import APIRouter, Response

from app.schemas import GeneratePdfRequest
from app.services.pdf_generator import generate_pdf_report

router = APIRouter(prefix="/reports", tags=["PDF Reports"])


@router.post("/generate")
def generate_report_pdf(payload: GeneratePdfRequest):
    pdf_bytes = generate_pdf_report(
        report_title=payload.report_title,
        user_summary=payload.user_summary,
        job_analysis=payload.job_analysis,
        salary_prediction=payload.salary_prediction,
        gig_earnings=payload.gig_earnings,
        fairness_summary=payload.fairness_summary,
        recommendations=payload.recommendations,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="fairwork-ai-report.pdf"'},
    )
