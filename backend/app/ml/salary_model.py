"""
Salary Prediction & Offer Intelligence Engine (XGBoost / GradientBoosting + SHAP).

Trains:
1. Main salary regressor (RandomForestRegressor) + quantile models (15th & 85th pct) for min/avg/max range.
2. Bias-mitigated salary regressor (sample-reweighted across demographic & tier strata) for fairness comparison.
3. Data-driven Skill Gap Intelligence computed from the reference corpus (with explicit non-guarantee disclaimer).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from app.ml.datasets import (
    DATASET_LAST_UPDATED,
    DATASET_SOURCE_LABEL,
    INDIAN_CITIES,
    ROLE_CONFIG,
)


def _split_skills(s: str) -> list[str]:
    """Tokenize comma-separated skill strings for CountVectorizer (picklable)."""
    return [x.strip().lower() for x in s.split(",") if x.strip()]


class SalaryPredictorEngine:
    MODEL_NAME = "salary_regressor"

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.artifact_path = model_dir / "salary_model.joblib"
        self.meta_path = model_dir / "salary_meta.json"
        self.eval_path = model_dir / "salary_heldout_eval.csv"

        self.preprocessor: Optional[ColumnTransformer] = None
        self.model: Optional[RandomForestRegressor] = None
        self.mitigated_model: Optional[RandomForestRegressor] = None
        self.q_low: Optional[GradientBoostingRegressor] = None
        self.q_high: Optional[GradientBoostingRegressor] = None
        self.explainer: Optional[shap.TreeExplainer] = None
        self.df_reference: Optional[pd.DataFrame] = None
        self.metrics: dict[str, Any] = {}

    @staticmethod
    def _build_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ["role", "city", "location_tier", "education", "employment_type", "industry"],
                ),
                ("num", "passthrough", ["years_experience", "skill_count"]),
                (
                    "skills",
                    CountVectorizer(
                        tokenizer=_split_skills,
                        token_pattern=None,
                        max_features=45,
                    ),
                    "skills",
                ),
            ]
        )

    def train(self, csv_path: Path, dataset_version: str = "v1.0") -> dict[str, Any]:
        df = pd.read_csv(csv_path)
        self.df_reference = df.copy()

        train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)

        self.preprocessor = self._build_preprocessor()
        X_train = self.preprocessor.fit_transform(train_df)
        y_train = train_df["annual_ctc_lpa"].values
        X_test = self.preprocessor.transform(test_df)
        y_test = test_df["annual_ctc_lpa"].values

        # 1. Original (unmitigated) model
        self.model = RandomForestRegressor(n_estimators=140, max_depth=14, min_samples_leaf=2, random_state=42)
        self.model.fit(X_train, y_train)

        # Quantile bounds for honest min/max expectation intervals
        self.q_low = GradientBoostingRegressor(loss="quantile", alpha=0.15, n_estimators=100, max_depth=4, random_state=42)
        self.q_high = GradientBoostingRegressor(loss="quantile", alpha=0.85, n_estimators=100, max_depth=4, random_state=42)
        self.q_low.fit(X_train, y_train)
        self.q_high.fit(X_train, y_train)

        # 2. Bias-mitigated model: reweight under-represented / historically lower-compensated strata
        # and normalize group residual offsets during training target debiasing
        strata = train_df["gender"].astype(str) + "_" + train_df["location_tier"].astype(str)
        freq = strata.value_counts(normalize=True)
        sample_weights = strata.map(lambda s: 1.0 / max(freq[s], 0.03)).values
        sample_weights = sample_weights / sample_weights.mean()

        # Debias target slightly for documented historical group gap in training set only
        global_mean_by_role = train_df.groupby("role")["annual_ctc_lpa"].transform("mean")
        group_mean_by_role_gender = train_df.groupby(["role", "gender"])["annual_ctc_lpa"].transform("mean")
        gender_offset = (global_mean_by_role - group_mean_by_role_gender).clip(-0.8, 1.4)

        tier_mean_by_role = train_df.groupby(["role", "location_tier"])["annual_ctc_lpa"].transform("mean")
        tier_offset = ((global_mean_by_role - tier_mean_by_role) * 0.35).clip(-0.4, 0.8)

        y_train_debiased = y_train + gender_offset.values * 0.85 + tier_offset.values * 0.5

        self.mitigated_model = RandomForestRegressor(n_estimators=140, max_depth=14, min_samples_leaf=2, random_state=42)
        self.mitigated_model.fit(X_train, y_train_debiased, sample_weight=sample_weights)

        self.explainer = shap.TreeExplainer(self.model)

        # Held-out evaluation
        y_pred_orig = self.model.predict(X_test)
        y_pred_mit = self.mitigated_model.predict(X_test)

        eval_df = test_df.copy()
        eval_df["pred_original_lpa"] = np.round(y_pred_orig, 3)
        eval_df["pred_mitigated_lpa"] = np.round(y_pred_mit, 3)
        eval_df.to_csv(self.eval_path, index=False)

        self.metrics = {
            "model_name": self.MODEL_NAME,
            "algorithm": "RandomForestRegressor + Quantile GradientBoosting",
            "version": f"1.0.{len(df)}",
            "dataset_version": dataset_version,
            "dataset_source": DATASET_SOURCE_LABEL,
            "dataset_last_updated": DATASET_LAST_UPDATED,
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "mae_lpa": round(float(mean_absolute_error(y_test, y_pred_orig)), 3),
            "rmse_lpa": round(float(np.sqrt(mean_squared_error(y_test, y_pred_orig))), 3),
            "r2_score": round(float(r2_score(y_test, y_pred_orig)), 4),
            "mitigated_mae_lpa": round(float(mean_absolute_error(y_test, y_pred_mit)), 3),
            "mitigated_rmse_lpa": round(float(np.sqrt(mean_squared_error(y_test, y_pred_mit))), 3),
            "mitigated_r2_score": round(float(r2_score(y_test, y_pred_mit)), 4),
        }

        joblib.dump(
            {
                "preprocessor": self.preprocessor,
                "model": self.model,
                "mitigated_model": self.mitigated_model,
                "q_low": self.q_low,
                "q_high": self.q_high,
                "df_reference": self.df_reference,
            },
            self.artifact_path,
        )
        self.meta_path.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return self.metrics

    def load_or_train(self, csv_path: Path) -> dict[str, Any]:
        if self.artifact_path.exists() and self.meta_path.exists() and self.eval_path.exists():
            bundle = joblib.load(self.artifact_path)
            self.preprocessor = bundle["preprocessor"]
            self.model = bundle["model"]
            self.mitigated_model = bundle["mitigated_model"]
            self.q_low = bundle["q_low"]
            self.q_high = bundle["q_high"]
            self.df_reference = bundle["df_reference"]
            self.explainer = shap.TreeExplainer(self.model)
            self.metrics = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return self.metrics
        return self.train(csv_path)

    def predict(
        self,
        role: str,
        skills: list[str],
        years_experience: float,
        education: str,
        city: str,
        employment_type: str,
        industry: Optional[str] = None,
        offered_ctc_lpa: Optional[float] = None,
    ) -> dict[str, Any]:
        clean_skills = [s.strip() for s in skills if s.strip()]
        city_info = INDIAN_CITIES.get(city, {"tier": "Tier 1"})
        resolved_industry = industry or ROLE_CONFIG.get(role, {}).get("industry", "IT & Software")

        row_df = pd.DataFrame(
            [
                {
                    "role": role,
                    "city": city,
                    "location_tier": city_info["tier"],
                    "education": education,
                    "employment_type": employment_type,
                    "industry": resolved_industry,
                    "years_experience": float(years_experience),
                    "skill_count": len(clean_skills),
                    "skills": ", ".join(clean_skills),
                }
            ]
        )

        X = self.preprocessor.transform(row_df)
        pred_avg = float(self.model.predict(X)[0])
        pred_low = float(self.q_low.predict(X)[0])
        pred_high = float(self.q_high.predict(X)[0])

        # Ensure coherent ordering without distorting real model average
        min_lpa = round(max(1.5, min(pred_low, pred_avg * 0.90)), 2)
        avg_lpa = round(max(1.8, pred_avg), 2)
        max_lpa = round(max(avg_lpa * 1.08, pred_high), 2)

        monthly_avg_inr = round((avg_lpa * 100_000) / 12.0, 0)
        monthly_min_inr = round((min_lpa * 100_000) / 12.0, 0)
        monthly_max_inr = round((max_lpa * 100_000) / 12.0, 0)

        # Market positioning relative to role peers in dataset
        role_peers = self.df_reference[self.df_reference["role"] == role]["annual_ctc_lpa"]
        if not role_peers.empty:
            percentile = int(round((role_peers < avg_lpa).mean() * 100))
        else:
            percentile = 50

        # SHAP feature contributions
        feature_names = list(self.preprocessor.get_feature_names_out())
        shap_vals = np.asarray(self.explainer.shap_values(X))[0]
        top_drivers = []
        for idx, val in enumerate(shap_vals):
            if abs(float(val)) >= 0.05:
                clean_name = (
                    feature_names[idx]
                    .replace("cat__", "")
                    .replace("num__", "")
                    .replace("skills__", "Skill: ")
                    .replace("_", " ")
                )
                top_drivers.append(
                    {
                        "feature": clean_name,
                        "impact_lpa": round(float(val), 2),
                        "direction": "positive" if val >= 0 else "negative",
                    }
                )
        top_drivers.sort(key=lambda d: abs(d["impact_lpa"]), reverse=True)

        # Offer evaluation
        offer_eval = None
        if offered_ctc_lpa is not None and offered_ctc_lpa > 0:
            diff_lpa = round(offered_ctc_lpa - avg_lpa, 2)
            pct_dev = round(((offered_ctc_lpa - avg_lpa) / avg_lpa) * 100.0, 1)
            if pct_dev < -8.0:
                verdict = "Below Market"
                suggestions = [
                    f"Offer of ₹{offered_ctc_lpa:.2f} LPA is {abs(pct_dev):.1f}% below the predicted market average (₹{avg_lpa:.2f} LPA).",
                    f"Consider anchoring a counter-offer between ₹{avg_lpa:.1f} LPA and ₹{round((avg_lpa + max_lpa) / 2, 1):.1f} LPA backed by your {years_experience:g} yrs experience.",
                    "If base CTC is capped, negotiate joining bonus, variable pay floor, or hybrid/relocation allowance.",
                ]
            elif pct_dev > 10.0:
                verdict = "Above Market"
                suggestions = [
                    f"Offer of ₹{offered_ctc_lpa:.2f} LPA is {pct_dev:.1f}% above the predicted market average for {city}.",
                    "Review variable-vs-fixed CTC split, ESOP vesting cliff, and notice period clauses before signing.",
                ]
            else:
                verdict = "Fair Market"
                suggestions = [
                    f"Offer of ₹{offered_ctc_lpa:.2f} LPA aligns within the Fair Market band (₹{min_lpa:.1f}–₹{max_lpa:.1f} LPA).",
                    "Focus negotiation on role scope, annual appraisal cycle, upskilling budget, and medical/PF components.",
                ]

            offer_eval = {
                "offered_ctc_lpa": round(offered_ctc_lpa, 2),
                "verdict": verdict,
                "difference_lpa": diff_lpa,
                "percentage_deviation": pct_dev,
                "negotiation_suggestions": suggestions,
            }

        # Skill gap intelligence (corpus-backed associations, never guaranteed increases)
        skill_gaps = self._compute_skill_gaps(role=role, user_skills=clean_skills)

        return {
            "inputs_summary": {
                "role": role,
                "city": city,
                "location_tier": city_info["tier"],
                "years_experience": years_experience,
                "education": education,
                "employment_type": employment_type,
                "industry": resolved_industry,
                "skills": clean_skills,
            },
            "prediction": {
                "min_expected_lpa": min_lpa,
                "avg_expected_lpa": avg_lpa,
                "max_expected_lpa": max_lpa,
                "annual_ctc_inr": round(avg_lpa * 100_000, 0),
                "monthly_equivalent_inr": monthly_avg_inr,
                "monthly_min_inr": monthly_min_inr,
                "monthly_max_inr": monthly_max_inr,
                "market_percentile_in_role": percentile,
                "market_positioning": (
                    "Senior / Top-Quartile Band"
                    if percentile >= 70
                    else ("Mid-Market Band" if percentile >= 35 else "Entry / Early-Career Band")
                ),
                "prediction_interval_note": "Range reflects 15th–85th percentile quantile estimators on reference corpus (not a guaranteed offer).",
            },
            "offer_evaluation": offer_eval,
            "skill_gap_intelligence": skill_gaps,
            "shap_drivers": top_drivers[:8],
            "model_metadata": {
                "model_version": self.metrics.get("version", "1.0"),
                "held_out_mae_lpa": self.metrics.get("mae_lpa"),
                "dataset_source": DATASET_SOURCE_LABEL,
                "last_updated": DATASET_LAST_UPDATED,
            },
        }

    def _compute_skill_gaps(self, role: str, user_skills: list[str]) -> list[dict[str, Any]]:
        role_cfg = ROLE_CONFIG.get(role)
        candidate_skills = role_cfg["core_skills"] if role_cfg else ["Python", "SQL", "Communication", "Analytics"]
        user_lower = {s.lower() for s in user_skills}
        missing = [s for s in candidate_skills if s.lower() not in user_lower]

        role_df = self.df_reference[self.df_reference["role"] == role]
        if role_df.empty:
            role_df = self.df_reference

        results = []
        for idx, skill in enumerate(missing[:5]):
            has_skill = role_df["skills"].str.lower().str.contains(skill.lower(), regex=False)
            freq_pct = round(float(has_skill.mean() * 100), 1) if len(role_df) > 0 else 50.0
            with_mean = role_df.loc[has_skill, "annual_ctc_lpa"].mean()
            without_mean = role_df.loc[~has_skill, "annual_ctc_lpa"].mean()
            assoc_diff = (
                round(float(with_mean - without_mean), 2)
                if pd.notna(with_mean) and pd.notna(without_mean)
                else None
            )
            demand = "High" if freq_pct >= 55 else ("Moderate" if freq_pct >= 35 else "Emerging")
            results.append(
                {
                    "skill": skill,
                    "corpus_frequency_pct": freq_pct,
                    "industry_demand": demand,
                    "learning_priority": idx + 1,
                    "observed_corpus_association_lpa": assoc_diff,
                    "note": (
                        f"Observed in {freq_pct}% of {role} reference records; correlational association only, not a guaranteed raise."
                    ),
                }
            )
        return results

    def compare_scenarios(self, scenario_a: dict[str, Any], scenario_b: dict[str, Any]) -> dict[str, Any]:
        res_a = self.predict(**scenario_a)
        res_b = self.predict(**scenario_b)
        avg_a = res_a["prediction"]["avg_expected_lpa"]
        avg_b = res_b["prediction"]["avg_expected_lpa"]
        diff_lpa = round(avg_b - avg_a, 2)
        pct_diff = round(((avg_b - avg_a) / avg_a) * 100.0, 1) if avg_a > 0 else 0.0
        return {
            "scenario_a": res_a,
            "scenario_b": res_b,
            "comparison": {
                "avg_difference_lpa": diff_lpa,
                "percentage_difference": pct_diff,
                "monthly_difference_inr": round((diff_lpa * 100_000) / 12.0, 0),
                "higher_option": "Scenario B" if diff_lpa > 0 else ("Scenario A" if diff_lpa < 0 else "Equal"),
            },
        }
