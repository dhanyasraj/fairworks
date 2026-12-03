"""Professional branded PDF Report Generator using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor("#101B35")
BLUE = colors.HexColor("#3563E9")
TEAL = colors.HexColor("#16B8A6")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F5F7FB")
BORDER = colors.HexColor("#E2E8F0")


def _fmt_inr(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"INR {val:,.0f}"


def generate_pdf_report(
    report_title: str,
    user_summary: str,
    job_analysis: Optional[dict[str, Any]] = None,
    salary_prediction: Optional[dict[str, Any]] = None,
    gig_earnings: Optional[dict[str, Any]] = None,
    fairness_summary: Optional[dict[str, Any]] = None,
    recommendations: Optional[list[str]] = None,
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "FWTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=NAVY,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "FWSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=MUTED,
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "FWSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "FWBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#182238"),
    )
    disclaimer_style = ParagraphStyle(
        "FWDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=MUTED,
    )

    story = []
    generated_at = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")

    # Header banner table
    header_tbl = Table(
        [
            [
                Paragraph("<b>FairWork AI</b> — Employment Intelligence Report", title_style),
                Paragraph(f"Generated: {generated_at}", subtitle_style),
            ]
        ],
        colWidths=[125 * mm, 48 * mm],
    )
    header_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                ("LINEBELOW", (0, 0), (-1, 0), 1.5, BLUE),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ]
        )
    )
    story.append(header_tbl)
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>{report_title}</b>", section_style))
    story.append(Paragraph(user_summary, body_style))

    # 1. Job Safety Section
    if job_analysis:
        story.append(Paragraph("1. Job Safety & Fraud Investigation", section_style))
        score = job_analysis.get("risk_score", "N/A")
        cat = job_analysis.get("risk_category", "N/A")
        summary = job_analysis.get("plain_language_summary", "")
        tbl_data = [
            ["Metric", "Result"],
            ["Job Risk Score", f"{score} / 100 ({cat})"],
            ["Signals Triggered", str(job_analysis.get("triggered_signal_count", 0))],
            ["Model Probability", f"{round(float(job_analysis.get('model_fraud_probability', 0)) * 100, 1)}%"],
        ]
        t = Table(tbl_data, colWidths=[55 * mm, 118 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("BACKGROUND", (0, 1), (-1, -1), BG_LIGHT),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 5))
        story.append(Paragraph(summary, body_style))

    # 2. Salary Intelligence Section
    if salary_prediction:
        story.append(Paragraph("2. Salary Intelligence", section_style))
        pred = salary_prediction.get("prediction", {})
        inp = salary_prediction.get("inputs_summary", {})
        tbl_data = [
            ["Attribute / Metric", "Value"],
            ["Role & City", f"{inp.get('role', 'N/A')} — {inp.get('city', 'N/A')}"],
            ["Expected Annual CTC Range", f"INR {pred.get('min_expected_lpa', 'N/A')} – {pred.get('max_expected_lpa', 'N/A')} LPA"],
            ["Average Expected CTC", f"INR {pred.get('avg_expected_lpa', 'N/A')} LPA ({_fmt_inr(pred.get('monthly_equivalent_inr'))}/mo)"],
            ["Market Positioning", str(pred.get("market_positioning", "N/A"))],
        ]
        offer = salary_prediction.get("offer_evaluation")
        if offer:
            tbl_data.append(
                [
                    "Offer Evaluation",
                    f"INR {offer.get('offered_ctc_lpa')} LPA — {offer.get('verdict')} ({offer.get('percentage_deviation'):+.1f}%)",
                ]
            )
        t = Table(tbl_data, colWidths=[55 * mm, 118 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("BACKGROUND", (0, 1), (-1, -1), BG_LIGHT),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(t)

    # 3. Gig Earnings Section
    if gig_earnings:
        story.append(Paragraph("3. Gig Worker Earnings Estimate", section_style))
        fpi = gig_earnings.get("fair_pay_indicator", {})
        tbl_data = [
            ["Metric", "Amount"],
            ["Category & City", f"{gig_earnings.get('category')} — {gig_earnings.get('city')}"],
            ["Gross Monthly Earnings", _fmt_inr(gig_earnings.get("gross_monthly_inr"))],
            ["Total Monthly Expenses", _fmt_inr(gig_earnings.get("total_expenses_monthly_inr"))],
            ["Net Monthly Earnings", _fmt_inr(gig_earnings.get("net_monthly_inr"))],
            ["Effective Hourly Rate", f"{_fmt_inr(gig_earnings.get('effective_hourly_inr'))}/hr"],
            ["Benchmark Status", f"{fpi.get('status', 'N/A')} (Est. benchmark only)"],
        ]
        t = Table(tbl_data, colWidths=[55 * mm, 118 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("BACKGROUND", (0, 1), (-1, -1), BG_LIGHT),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(t)

    # 4. Fairness Insights Section
    if fairness_summary:
        story.append(Paragraph("4. Algorithmic Fairness Evaluation Summary", section_style))
        orig = fairness_summary.get("original_model", {})
        mit = fairness_summary.get("mitigated_model", {})
        tbl_data = [
            ["Model Variant", "Overall Status", "Held-out MAE (LPA)", "RMSE (LPA)"],
            ["Original Model", str(orig.get("overall_status")), str(orig.get("overall_mae_lpa")), str(orig.get("overall_rmse_lpa"))],
            ["Bias-Mitigated Model", str(mit.get("overall_status")), str(mit.get("overall_mae_lpa")), str(mit.get("overall_rmse_lpa"))],
        ]
        t = Table(tbl_data, colWidths=[58 * mm, 35 * mm, 40 * mm, 40 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(t)

    # 5. Recommendations
    recs = recommendations or []
    if job_analysis and job_analysis.get("next_steps"):
        recs = recs + job_analysis["next_steps"]
    if recs:
        story.append(Paragraph("5. Recommended Next Steps", section_style))
        for item in recs[:8]:
            story.append(Paragraph(f"• {item}", body_style))

    # Disclaimer
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "<b>Disclaimer:</b> FairWork AI provides automated risk indicators, market salary estimates, and "
            "arithmetic gig calculations based on curated reference data and trained ML models. Results are indicative "
            "and do not constitute legal, financial, or guaranteed employment advice. Verify employers independently "
            "and report cyber fraud in India via cybercrime.gov.in or Helpline 1930.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()
