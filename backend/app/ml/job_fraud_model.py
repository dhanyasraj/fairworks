"""
Fake Job Detection Engine with Scikit-learn + SHAP Explainability.

Combines:
1. Trained RandomForestClassifier over TF-IDF n-grams + 10 structured fraud-signal features.
2. SHAP TreeExplainer for genuine feature-level and keyword-level attribution.
3. Forensic phrase highlighting in the user's original job description.
4. Clear separation of Model Findings, Verified External Evidence, and User-Provided Info.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from app.ml.datasets import DATASET_LAST_UPDATED, DATASET_SOURCE_LABEL

FREE_EMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "yahoo.co.in",
    "outlook.com",
    "hotmail.com",
    "rediffmail.com",
    "proton.me",
    "protonmail.com",
}

SUSPICIOUS_URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "forms.gle",
    "t.me",
    "wa.me",
    "rb.gy",
    "cutt.ly",
}

SUSPICIOUS_TLDS = {".xyz", ".top", ".click", ".loan", ".work", ".buzz"}

SIGNAL_PATTERNS = {
    "upfront_payment": {
        "label": "Upfront Payment / Registration Fee Request",
        "weight_hint": "High-severity indicator when combined with other signals",
        "patterns": [
            r"registration\s*fee",
            r"security\s*deposit",
            r"refundable\s*(?:fee|deposit|amount|charges?)",
            r"training\s*(?:fee|kit|charges?|deposit)",
            r"id\s*card\s*(?:fee|charges?|processing)",
            r"laptop\s*(?:kit|deposit|charges?)",
            r"pay\s*(?:rs\.?|inr|₹)?\s*\d+",
            r"transfer\s*(?:via\s*)?upi",
            r"certification\s*deposit",
        ],
    },
    "sensitive_pii": {
        "label": "Premature Sensitive Personal Info / KYC Request",
        "weight_hint": "Legitimate employers verify KYC only after formal offer acceptance",
        "patterns": [
            r"aadhaar",
            r"aadhar",
            r"pan\s*card",
            r"bank\s*account\s*details",
            r"share\s*otp",
            r"\botp\b",
            r"debit\s*card",
            r"cvv",
        ],
    },
    "urgency_pressure": {
        "label": "Urgent Pressure Tactics",
        "weight_hint": "Creates artificial time pressure to skip verification",
        "patterns": [
            r"urgent\s*hiring",
            r"immediate\s*joining",
            r"apply\s*within\s*\d+\s*hours?",
            r"limited\s*seats",
            r"before\s*slot\s*closes",
            r"instant\s*joining\s*today",
            r"message\s*immediately",
        ],
    },
    "suspicious_interview_process": {
        "label": "Bypassed Interview / Unofficial Messaging Process",
        "weight_hint": "Offers skipping formal interviews or moving straight to WhatsApp/Telegram",
        "patterns": [
            r"no\s*(?:experience\s*or\s*)?interview\s*required",
            r"direct\s*offer\s*letter",
            r"on\s*whatsapp",
            r"telegram\s*or\s*whatsapp",
            r"via\s*telegram",
            r"no\s*interview",
        ],
    },
    "unrealistic_earnings": {
        "label": "Unrealistic Earnings / Zero-Skill Income Claims",
        "weight_hint": "Promises disproportionately high pay for minimal hours or zero skill",
        "patterns": [
            r"earn\s*(?:daily|rs\.?|inr|₹)",
            r"guaranteed\s*(?:income|payout|commission|stipend)",
            r"working\s*just\s*\d+\s*hours?\s*daily",
            r"zero\s*technical\s*skills",
            r"anyone\s*can\s*apply",
            r"form\s*filling",
            r"from\s*mobile",
        ],
    },
    "vague_responsibilities": {
        "label": "Vague Job Responsibilities",
        "weight_hint": "Lacks concrete technical tasks, deliverables, or team context",
        "patterns": [
            r"data\s*entry",
            r"typing\s*services",
            r"simple\s*copy\s*paste",
            r"task\s*allocation",
        ],
    },
    "poor_formatting": {
        "label": "Aggressive Punctuation / Misleading Formatting",
        "weight_hint": "Excessive exclamation marks or all-caps urgency markers",
        "patterns": [
            r"!{2,}",
            r"\bURGENT\b",
            r"\bGUARANTEED\b",
        ],
    },
}


def extract_domain(email: str) -> str:
    if "@" in email:
        return email.strip().lower().split("@", 1)[1]
    return ""


def inspect_structured_signals(
    description: str,
    company_name: str = "",
    recruiter_email: str = "",
    salary_offered_lpa: Optional[float] = None,
    application_url: str = "",
    recruiter_contact: str = "",
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract numeric 10-signal features, structured signal explanations, and text highlight spans."""
    text = description or ""
    text_lower = text.lower()
    email_domain = extract_domain(recruiter_email)
    parsed_url = urlparse(application_url.strip()) if application_url.strip() else None
    url_host = (parsed_url.netloc or "").lower() if parsed_url else ""

    # 1. Free email domain
    is_free_email = 1.0 if email_domain in FREE_EMAIL_DOMAINS else 0.0

    # 2. Missing / unverifiable company info
    missing_company = 1.0 if len(company_name.strip()) < 2 else 0.0

    # 3. Unrealistic salary promise (contextual: very high offer paired with entry/vague cues or > 35 LPA on non-senior vague posting)
    unrealistic_salary = 0.0
    if salary_offered_lpa is not None:
        if salary_offered_lpa >= 20.0 and ("fresher" in text_lower or "no experience" in text_lower or "part-time" in text_lower):
            unrealistic_salary = 1.0
        elif salary_offered_lpa >= 45.0 and len(text.split()) < 45:
            unrealistic_salary = 1.0

    # 4-8 & 10. Pattern matches + highlight spans
    pattern_counts: dict[str, int] = {}
    highlights: list[dict[str, Any]] = []

    for key, cfg in SIGNAL_PATTERNS.items():
        count = 0
        for pat in cfg["patterns"]:
            for match in re.finditer(pat, text, flags=re.IGNORECASE):
                count += 1
                highlights.append(
                    {
                        "start": match.start(),
                        "end": match.end(),
                        "phrase": text[match.start() : match.end()],
                        "signal": key,
                        "label": cfg["label"],
                    }
                )
        pattern_counts[key] = count

    # Deduplicate overlapping highlight spans
    highlights.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    merged_highlights: list[dict[str, Any]] = []
    last_end = -1
    for h in highlights:
        if h["start"] >= last_end:
            merged_highlights.append(h)
            last_end = h["end"]

    # 7. Suspicious URL & domain mismatch
    suspicious_url = 0.0
    url_reasons: list[str] = []
    if url_host:
        if any(s in url_host for s in SUSPICIOUS_URL_SHORTENERS):
            suspicious_url = 1.0
            url_reasons.append("Uses a link shortener or messaging redirect rather than an official careers domain.")
        if any(url_host.endswith(tld) for tld in SUSPICIOUS_TLDS):
            suspicious_url = 1.0
            url_reasons.append(f"Domain uses a high-abuse TLD ({url_host}).")
        if parsed_url and parsed_url.scheme == "http":
            suspicious_url = max(suspicious_url, 0.5)
            url_reasons.append("Application URL does not use HTTPS encryption.")
        if email_domain and email_domain not in FREE_EMAIL_DOMAINS:
            email_root = email_domain.split(".")[0]
            if email_root and email_root not in url_host and len(company_name.strip()) > 2:
                comp_token = re.sub(r"[^a-z0-9]", "", company_name.lower())[:6]
                if comp_token and comp_token not in url_host:
                    suspicious_url = 1.0
                    url_reasons.append("Company name, recruiter email domain, and application URL host do not align.")
        if "-" in url_host and any(w in url_host for w in ["careers", "hire", "hr", "jobs", "portal"]):
            suspicious_url = 1.0
            url_reasons.append("Hyphenated lookalike recruitment domain pattern detected.")

    # 9. Poorly structured / short vague description
    word_count = len(text.split())
    vague_structure = 1.0 if (word_count < 28 or pattern_counts["vague_responsibilities"] > 0 or pattern_counts["poor_formatting"] > 0) else 0.0

    # Numeric feature vector (order fixed for ML + SHAP)
    numeric_features = {
        "free_email_domain": is_free_email,
        "missing_company_info": missing_company,
        "unrealistic_salary_promise": 1.0 if (unrealistic_salary > 0 or pattern_counts["unrealistic_earnings"] > 0) else 0.0,
        "vague_responsibilities": 1.0 if pattern_counts["vague_responsibilities"] > 0 or word_count < 24 else 0.0,
        "upfront_payment_request": min(float(pattern_counts["upfront_payment"]), 3.0),
        "sensitive_pii_request": min(float(pattern_counts["sensitive_pii"]), 3.0),
        "suspicious_url_or_mismatch": suspicious_url,
        "urgent_pressure_tactics": min(float(pattern_counts["urgency_pressure"]), 3.0),
        "poor_description_structure": vague_structure,
        "suspicious_interview_or_payment_process": min(float(pattern_counts["suspicious_interview_process"]), 3.0),
    }

    # Build human-readable 10-signal breakdown
    signal_breakdown = [
        {
            "id": "free_email_domain",
            "name": "Recruiter Email Domain",
            "triggered": bool(is_free_email),
            "severity": "medium" if is_free_email else "none",
            "detail": (
                f"Recruiter email uses a free webmail provider (@{email_domain}). Startups sometimes use free email, so this alone is not proof of fraud."
                if is_free_email
                else (f"Uses domain @{email_domain}." if email_domain else "No recruiter email provided to verify domain.")
            ),
        },
        {
            "id": "missing_company_info",
            "name": "Company Information Completeness",
            "triggered": bool(missing_company),
            "severity": "medium" if missing_company else "none",
            "detail": (
                "Company name is missing or too brief to corroborate."
                if missing_company
                else f"Company name '{company_name.strip()}' provided by user (requires independent registry/site check)."
            ),
        },
        {
            "id": "unrealistic_salary_promise",
            "name": "Salary Realism Check",
            "triggered": bool(numeric_features["unrealistic_salary_promise"]),
            "severity": "high" if numeric_features["unrealistic_salary_promise"] else "none",
            "detail": (
                "Compensation claims appear unusually high relative to stated experience or daily payout promises."
                if numeric_features["unrealistic_salary_promise"]
                else "No extreme unrealistic compensation claims detected."
            ),
        },
        {
            "id": "vague_responsibilities",
            "name": "Job Responsibility Specificity",
            "triggered": bool(numeric_features["vague_responsibilities"]),
            "severity": "medium" if numeric_features["vague_responsibilities"] else "none",
            "detail": (
                "Description lacks specific role deliverables or relies on generic typing/data-entry phrasing."
                if numeric_features["vague_responsibilities"]
                else "Role description contains concrete duties or context."
            ),
        },
        {
            "id": "upfront_payment_request",
            "name": "Registration Fee / Upfront Payment",
            "triggered": pattern_counts["upfront_payment"] > 0,
            "severity": "critical" if pattern_counts["upfront_payment"] > 0 else "none",
            "detail": (
                f"Detected {pattern_counts['upfront_payment']} phrase(s) requesting registration fees, security deposits, or kit charges."
                if pattern_counts["upfront_payment"] > 0
                else "No upfront payment or security deposit requests detected."
            ),
        },
        {
            "id": "sensitive_pii_request",
            "name": "Sensitive Personal / KYC Data Request",
            "triggered": pattern_counts["sensitive_pii"] > 0,
            "severity": "critical" if pattern_counts["sensitive_pii"] > 0 else "none",
            "detail": (
                f"Detected {pattern_counts['sensitive_pii']} request(s) for Aadhaar, PAN, OTP, or bank details prematurely."
                if pattern_counts["sensitive_pii"] > 0
                else "No premature KYC/banking data requests found."
            ),
        },
        {
            "id": "suspicious_url_or_mismatch",
            "name": "Application URL & Domain Alignment",
            "triggered": suspicious_url > 0,
            "severity": "high" if suspicious_url >= 1.0 else ("medium" if suspicious_url > 0 else "none"),
            "detail": (
                " ".join(url_reasons)
                if url_reasons
                else ("Application URL uses HTTPS and shows no obvious domain-mismatch syntax flags." if url_host else "No application URL provided.")
            ),
        },
        {
            "id": "urgent_pressure_tactics",
            "name": "Urgency & Scarcity Pressure",
            "triggered": pattern_counts["urgency_pressure"] > 0,
            "severity": "medium" if pattern_counts["urgency_pressure"] > 0 else "none",
            "detail": (
                f"Detected {pattern_counts['urgency_pressure']} artificial urgency cue(s) pushing immediate action."
                if pattern_counts["urgency_pressure"] > 0
                else "No high-pressure deadline tactics detected."
            ),
        },
        {
            "id": "poor_description_structure",
            "name": "Structure & Writing Quality",
            "triggered": bool(vague_structure),
            "severity": "low" if vague_structure else "none",
            "detail": (
                "Posting is unusually short or uses aggressive punctuation/formatting."
                if vague_structure
                else "Posting length and structure appear standard."
            ),
        },
        {
            "id": "suspicious_interview_or_payment_process",
            "name": "Interview & Onboarding Process",
            "triggered": pattern_counts["suspicious_interview_process"] > 0,
            "severity": "high" if pattern_counts["suspicious_interview_process"] > 0 else "none",
            "detail": (
                "Indicates skipped interviews, instant direct offers, or unofficial WhatsApp/Telegram onboarding."
                if pattern_counts["suspicious_interview_process"] > 0
                else "No bypassed-interview or unofficial chat-only onboarding cues detected."
            ),
        },
    ]

    return numeric_features, signal_breakdown, merged_highlights


class JobFraudDetector:
    MODEL_NAME = "job_fraud_classifier"
    NUMERIC_FEATURE_NAMES = [
        "free_email_domain",
        "missing_company_info",
        "unrealistic_salary_promise",
        "vague_responsibilities",
        "upfront_payment_request",
        "sensitive_pii_request",
        "suspicious_url_or_mismatch",
        "urgent_pressure_tactics",
        "poor_description_structure",
        "suspicious_interview_or_payment_process",
    ]

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.artifact_path = model_dir / "job_fraud_model.joblib"
        self.meta_path = model_dir / "job_fraud_meta.json"
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[RandomForestClassifier] = None
        self.explainer: Optional[shap.TreeExplainer] = None
        self.metrics: dict[str, Any] = {}

    def _featurize_dataframe(self, df: pd.DataFrame) -> csr_matrix:
        texts = (
            df["title"].fillna("")
            + " "
            + df["company_name"].fillna("")
            + " "
            + df["description"].fillna("")
        ).tolist()
        tfidf_mat = self.vectorizer.transform(texts)

        num_rows = []
        for _, row in df.iterrows():
            sal = row.get("offered_salary_lpa")
            sal_val = float(sal) if pd.notna(sal) else None
            feats, _, _ = inspect_structured_signals(
                description=str(row.get("description", "")),
                company_name=str(row.get("company_name", "")),
                recruiter_email=str(row.get("recruiter_email", "")),
                salary_offered_lpa=sal_val,
                application_url=str(row.get("application_url", "")),
            )
            num_rows.append([feats[k] for k in self.NUMERIC_FEATURE_NAMES])

        num_sparse = csr_matrix(np.array(num_rows, dtype=np.float64))
        return hstack([tfidf_mat, num_sparse]).tocsr()

    def train(self, csv_path: Path, dataset_version: str = "v1.0") -> dict[str, Any]:
        df = pd.read_csv(csv_path)
        train_df, test_df = train_test_split(
            df, test_size=0.25, random_state=42, stratify=df["is_fraud"]
        )

        self.vectorizer = TfidfVectorizer(
            max_features=180,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
        )
        train_texts = (
            train_df["title"].fillna("")
            + " "
            + train_df["company_name"].fillna("")
            + " "
            + train_df["description"].fillna("")
        ).tolist()
        self.vectorizer.fit(train_texts)

        X_train = self._featurize_dataframe(train_df)
        y_train = train_df["is_fraud"].astype(int).values
        X_test = self._featurize_dataframe(test_df)
        y_test = test_df["is_fraud"].astype(int).values

        self.classifier = RandomForestClassifier(
            n_estimators=140,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
        )
        self.classifier.fit(X_train, y_train)
        self.explainer = shap.TreeExplainer(self.classifier)

        y_pred = self.classifier.predict(X_test)
        cm = confusion_matrix(y_test, y_pred).tolist()

        self.metrics = {
            "model_name": self.MODEL_NAME,
            "algorithm": "RandomForestClassifier (TF-IDF + 10 Forensic Signals)",
            "version": f"1.0.{len(df)}",
            "dataset_version": dataset_version,
            "dataset_source": DATASET_SOURCE_LABEL,
            "dataset_last_updated": DATASET_LAST_UPDATED,
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "confusion_matrix": {
                "labels": ["Legitimate", "Fraudulent"],
                "matrix": cm,
            },
        }

        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "classifier": self.classifier,
            },
            self.artifact_path,
        )
        self.meta_path.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return self.metrics

    def load_or_train(self, csv_path: Path) -> dict[str, Any]:
        if self.artifact_path.exists() and self.meta_path.exists():
            bundle = joblib.load(self.artifact_path)
            self.vectorizer = bundle["vectorizer"]
            self.classifier = bundle["classifier"]
            self.explainer = shap.TreeExplainer(self.classifier)
            self.metrics = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return self.metrics
        return self.train(csv_path)

    def analyze(
        self,
        description: str,
        title: str = "",
        company_name: str = "",
        recruiter_email: str = "",
        salary_offered_lpa: Optional[float] = None,
        application_url: str = "",
        recruiter_contact: str = "",
    ) -> dict[str, Any]:
        numeric_feats, signal_breakdown, highlights = inspect_structured_signals(
            description=description,
            company_name=company_name,
            recruiter_email=recruiter_email,
            salary_offered_lpa=salary_offered_lpa,
            application_url=application_url,
            recruiter_contact=recruiter_contact,
        )

        combined_text = f"{title} {company_name} {description}".strip()
        tfidf_vec = self.vectorizer.transform([combined_text])
        num_vec = csr_matrix(np.array([[numeric_feats[k] for k in self.NUMERIC_FEATURE_NAMES]], dtype=np.float64))
        X = hstack([tfidf_vec, num_vec]).tocsr()

        fraud_prob = float(self.classifier.predict_proba(X)[0][1])

        # Guardrail: never treat a single weak signal (like free email alone) as conclusive fraud
        triggered_count = sum(1 for s in signal_breakdown if s["triggered"])
        critical_count = sum(1 for s in signal_breakdown if s["triggered"] and s["severity"] == "critical")

        raw_score = fraud_prob * 100.0
        if triggered_count <= 1 and critical_count == 0 and raw_score > 45.0:
            raw_score = min(raw_score, 38.0)

        risk_score = int(round(max(0.0, min(100.0, raw_score))))
        if risk_score <= 30:
            risk_category = "Low Risk"
        elif risk_score <= 60:
            risk_category = "Suspicious"
        else:
            risk_category = "High Risk"

        # Compute real SHAP explanations
        X_dense = X.toarray()
        shap_vals = self.explainer.shap_values(X_dense)
        # Handle both list-per-class and 3D array output across SHAP versions
        if isinstance(shap_vals, list):
            class1_shap = np.asarray(shap_vals[1])[0]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            class1_shap = shap_vals[0, :, 1]
        else:
            class1_shap = np.asarray(shap_vals)[0]

        tfidf_names = list(self.vectorizer.get_feature_names_out())
        all_feature_names = [f"keyword: {t}" for t in tfidf_names] + [
            f"signal: {k.replace('_', ' ')}" for k in self.NUMERIC_FEATURE_NAMES
        ]

        explanations = []
        for idx, val in enumerate(class1_shap):
            feat_val = float(X_dense[0, idx])
            if feat_val > 0 or abs(float(val)) >= 0.015:
                explanations.append(
                    {
                        "feature": all_feature_names[idx],
                        "feature_value": round(feat_val, 3),
                        "shap_impact": round(float(val), 4),
                        "direction": "increases_risk" if val > 0 else "reduces_risk",
                        "kind": "signal" if idx >= len(tfidf_names) else "keyword",
                    }
                )
        explanations.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)

        # Next steps tailored to risk level
        if risk_category == "High Risk":
            next_steps = [
                "Do NOT pay any registration fee, security deposit, or kit/training charge.",
                "Do NOT share Aadhaar, PAN, bank account numbers, or OTPs.",
                "Verify the role independently on the official company careers page (do not trust links in the message).",
                "If money was already transferred or requested via UPI/WhatsApp, report at cybercrime.gov.in or call 1930.",
            ]
        elif risk_category == "Suspicious":
            next_steps = [
                "Verify the recruiter's identity via LinkedIn and the company's official domain before replying.",
                "Request a formal video/in-person interview schedule and an official offer letter from a corporate domain.",
                "Decline any request for upfront fees or sensitive KYC documents prior to onboarding.",
            ]
        else:
            next_steps = [
                "Standard automated checks found low scam indicators, though you should still confirm the company domain and interview schedule.",
                "Never pay placement or verification fees even for seemingly legitimate listings.",
            ]

        email_domain = extract_domain(recruiter_email)
        parsed_url = urlparse(application_url.strip()) if application_url.strip() else None

        return {
            "risk_score": risk_score,
            "risk_category": risk_category,
            "model_fraud_probability": round(fraud_prob, 4),
            "triggered_signal_count": triggered_count,
            "signal_breakdown": signal_breakdown,
            "highlighted_phrases": highlights,
            "shap_explanations": explanations[:12],
            "plain_language_summary": self._build_summary(risk_category, risk_score, signal_breakdown),
            "next_steps": next_steps,
            "evidence_separation": {
                "model_findings": {
                    "model_name": self.metrics.get("algorithm", "RandomForestClassifier"),
                    "model_version": self.metrics.get("version", "1.0"),
                    "predicted_fraud_probability": round(fraud_prob, 4),
                    "explainability_method": "SHAP TreeExplainer",
                },
                "verified_external_evidence": {
                    "email_domain_classification": (
                        "Known free webmail domain"
                        if email_domain in FREE_EMAIL_DOMAINS
                        else ("Corporate/custom domain syntax" if email_domain else "Not provided")
                    ),
                    "url_syntax_check": (
                        f"Scheme: {parsed_url.scheme or 'none'}, Host: {parsed_url.netloc or 'none'}"
                        if parsed_url and application_url.strip()
                        else "Not provided"
                    ),
                    "corporate_registry_lookup": "Unavailable offline — verify CIN/LLP registration manually on MCA (mca.gov.in) or official company website.",
                },
                "user_provided_info": {
                    "company_name": company_name.strip() or "Not provided",
                    "recruiter_email": recruiter_email.strip() or "Not provided",
                    "salary_offered_lpa": salary_offered_lpa,
                    "application_url": application_url.strip() or "Not provided",
                    "recruiter_contact": recruiter_contact.strip() or "Not provided",
                },
            },
            "disclaimer": (
                "Automated results are indicative risk assessments derived from text and structural signals, "
                "not a definitive legal guarantee of legitimacy or fraud. Always verify offers via official corporate channels."
            ),
        }

    @staticmethod
    def _build_summary(risk_category: str, risk_score: int, breakdown: list[dict[str, Any]]) -> str:
        triggered = [s["name"] for s in breakdown if s["triggered"]]
        if not triggered:
            return (
                f"Classified as {risk_category} ({risk_score}/100). None of the 10 common scam patterns triggered, "
                "though standard employer verification is still recommended."
            )
        top = ", ".join(triggered[:3])
        return (
            f"Classified as {risk_category} ({risk_score}/100). "
            f"Key contributing indicators: {top}. Multiple independent signals were evaluated together rather than relying on a single indicator."
        )
