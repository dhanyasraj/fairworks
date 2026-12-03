"""
Algorithmic Fairness Evaluation Module for the Salary Prediction Model.

Evaluates held-out predictions across:
- Gender
- Location Tier (Tier 1 vs Tier 2)
- Experience Level (Entry 0-2 yrs, Mid 3-6 yrs, Senior 7+ yrs)

Metrics:
- Group-wise MAE & RMSE
- Error distribution (mean signed residual, median error, p90 absolute error)
- Demographic Parity Difference & Equal Opportunity Difference defined explicitly
  on the binary high-compensation threshold (Annual CTC >= INR 12 LPA).
- Original vs Bias-Mitigated model comparison with explicit accuracy-fairness trade-offs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from app.ml.datasets import DATASET_LAST_UPDATED, DATASET_SOURCE_LABEL

HIGH_PAY_THRESHOLD_LPA = 12.0


def _compute_group_metrics(
    df: pd.DataFrame,
    group_col: str,
    pred_col: str,
    mae_gap_warn: float,
    mae_gap_fail: float,
    parity_warn: float,
    parity_fail: float,
) -> dict[str, Any]:
    groups = []
    positive_rates = []
    tpr_rates = []
    maes = []

    y_true_all = df["annual_ctc_lpa"].values
    y_pred_all = df[pred_col].values

    for group_val, gdf in df.groupby(group_col, sort=True):
        y_t = gdf["annual_ctc_lpa"].values
        y_p = gdf[pred_col].values
        abs_err = np.abs(y_t - y_p)
        signed_err = y_p - y_t

        mae = float(mean_absolute_error(y_t, y_p))
        rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))

        pred_pos = (y_p >= HIGH_PAY_THRESHOLD_LPA).astype(int)
        true_pos = (y_t >= HIGH_PAY_THRESHOLD_LPA).astype(int)
        selection_rate = float(pred_pos.mean())

        pos_mask = true_pos == 1
        tpr = float(pred_pos[pos_mask].mean()) if pos_mask.sum() > 0 else None

        maes.append(mae)
        positive_rates.append(selection_rate)
        if tpr is not None:
            tpr_rates.append(tpr)

        groups.append(
            {
                "group": str(group_val),
                "sample_size": int(len(gdf)),
                "mae_lpa": round(mae, 3),
                "rmse_lpa": round(rmse, 3),
                "mean_predicted_lpa": round(float(y_p.mean()), 2),
                "mean_actual_lpa": round(float(y_t.mean()), 2),
                "error_distribution": {
                    "mean_signed_error_lpa": round(float(signed_err.mean()), 3),
                    "median_abs_error_lpa": round(float(np.median(abs_err)), 3),
                    "p90_abs_error_lpa": round(float(np.percentile(abs_err, 90)), 3),
                },
                "high_pay_selection_rate": round(selection_rate, 4),
                "equal_opportunity_tpr": round(tpr, 4) if tpr is not None else None,
            }
        )

    mae_disparity = round(max(maes) - min(maes), 3) if len(maes) >= 2 else 0.0
    dpd = round(max(positive_rates) - min(positive_rates), 4) if len(positive_rates) >= 2 else 0.0
    eod = round(max(tpr_rates) - min(tpr_rates), 4) if len(tpr_rates) >= 2 else 0.0

    # Status classification based on configurable thresholds
    if mae_disparity >= mae_gap_fail or dpd >= parity_fail or eod >= parity_fail:
        status = "FAIL"
    elif mae_disparity >= mae_gap_warn or dpd >= parity_warn or eod >= parity_warn:
        status = "WARNING"
    else:
        status = "PASS"

    return {
        "dimension": group_col,
        "overall_mae_lpa": round(float(mean_absolute_error(y_true_all, y_pred_all)), 3),
        "overall_rmse_lpa": round(float(np.sqrt(mean_squared_error(y_true_all, y_pred_all))), 3),
        "mae_disparity_lpa": mae_disparity,
        "demographic_parity_difference": dpd,
        "equal_opportunity_difference": eod,
        "status": status,
        "groups": groups,
    }


def evaluate_fairness(
    eval_csv: Path,
    mae_gap_warn: float = 0.25,
    mae_gap_fail: float = 0.50,
    parity_warn: float = 0.08,
    parity_fail: float = 0.15,
) -> dict[str, Any]:
    df = pd.read_csv(eval_csv)

    dimensions = ["gender", "location_tier", "experience_level"]
    original_eval = {}
    mitigated_eval = {}

    for dim in dimensions:
        original_eval[dim] = _compute_group_metrics(
            df, dim, "pred_original_lpa", mae_gap_warn, mae_gap_fail, parity_warn, parity_fail
        )
        mitigated_eval[dim] = _compute_group_metrics(
            df, dim, "pred_mitigated_lpa", mae_gap_warn, mae_gap_fail, parity_warn, parity_fail
        )

    def overall_status(eval_dict: dict[str, Any]) -> str:
        statuses = [v["status"] for v in eval_dict.values()]
        if "FAIL" in statuses:
            return "FAIL"
        if "WARNING" in statuses:
            return "WARNING"
        return "PASS"

    y_true = df["annual_ctc_lpa"].values
    orig_mae = float(mean_absolute_error(y_true, df["pred_original_lpa"].values))
    orig_rmse = float(np.sqrt(mean_squared_error(y_true, df["pred_original_lpa"].values)))
    mit_mae = float(mean_absolute_error(y_true, df["pred_mitigated_lpa"].values))
    mit_rmse = float(np.sqrt(mean_squared_error(y_true, df["pred_mitigated_lpa"].values)))

    return {
        "evaluation_dataset": {
            "total_held_out_samples": int(len(df)),
            "source": DATASET_SOURCE_LABEL,
            "last_updated": DATASET_LAST_UPDATED,
            "classification_threshold_definition": (
                f"Demographic Parity & Equal Opportunity are defined on the binary high-compensation threshold: "
                f"Predicted/Actual Annual CTC >= ₹{HIGH_PAY_THRESHOLD_LPA:.0f} LPA."
            ),
        },
        "thresholds": {
            "mae_gap_warning_lpa": mae_gap_warn,
            "mae_gap_fail_lpa": mae_gap_fail,
            "parity_warning": parity_warn,
            "parity_fail": parity_fail,
        },
        "original_model": {
            "label": "Original Salary Regressor",
            "overall_status": overall_status(original_eval),
            "overall_mae_lpa": round(orig_mae, 3),
            "overall_rmse_lpa": round(orig_rmse, 3),
            "dimensions": original_eval,
        },
        "mitigated_model": {
            "label": "Bias-Mitigated Regressor (Strata Reweighing + Residual Debiasing)",
            "overall_status": overall_status(mitigated_eval),
            "overall_mae_lpa": round(mit_mae, 3),
            "overall_rmse_lpa": round(mit_rmse, 3),
            "dimensions": mitigated_eval,
        },
        "tradeoff_summary": {
            "mae_change_lpa": round(mit_mae - orig_mae, 3),
            "rmse_change_lpa": round(mit_rmse - orig_rmse, 3),
            "gender_dpd_change": round(
                mitigated_eval["gender"]["demographic_parity_difference"]
                - original_eval["gender"]["demographic_parity_difference"],
                4,
            ),
            "gender_eod_change": round(
                mitigated_eval["gender"]["equal_opportunity_difference"]
                - original_eval["gender"]["equal_opportunity_difference"],
                4,
            ),
            "tier_dpd_change": round(
                mitigated_eval["location_tier"]["demographic_parity_difference"]
                - original_eval["location_tier"]["demographic_parity_difference"],
                4,
            ),
        },
        "limitations": [
            "Passing a single fairness metric (such as Demographic Parity Difference) does NOT prove a model is completely unbiased across unmeasured intersections or real-world hiring pipelines.",
            "Evaluation uses a held-out split of the calibrated reference dataset; subgroup sample sizes (e.g., Non-Binary n is smaller) widen confidence bounds.",
            "Post-training/reweighted debiasing can introduce a measurable accuracy-fairness trade-off (see MAE/RMSE delta above) and cannot correct structural wage inequity outside the model.",
        ],
    }
