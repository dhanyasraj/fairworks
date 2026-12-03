"""
Gig Worker Earnings Calculator & Indian City Benchmark Reference Engine.
Uses transparent arithmetic formulas and documented local benchmark estimates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import pandas as pd

from app.ml.datasets import DATASET_LAST_UPDATED


class GigEarningsCalculator:
    def __init__(self, benchmark_csv: Path):
        self.benchmark_csv = benchmark_csv
        self.benchmarks = pd.read_csv(benchmark_csv)

    def calculate(
        self,
        category: str,
        city: str,
        hours_per_week: float,
        experience_months: int,
        avg_daily_tasks: float,
        avg_earnings_per_task: float,
        fuel_weekly: float = 0.0,
        vehicle_maintenance_weekly: float = 0.0,
        internet_mobile_weekly: float = 0.0,
        platform_commission_pct: float = 0.0,
        equipment_weekly: float = 0.0,
        other_expenses_weekly: float = 0.0,
        working_days_per_week: float = 6.0,
    ) -> dict:
        # Transparent formulas
        gross_weekly = avg_daily_tasks * working_days_per_week * avg_earnings_per_task
        gross_monthly = gross_weekly * 4.33

        commission_cost_weekly = gross_weekly * (platform_commission_pct / 100.0)
        direct_expenses_weekly = (
            fuel_weekly
            + vehicle_maintenance_weekly
            + internet_mobile_weekly
            + equipment_weekly
            + other_expenses_weekly
        )
        total_expenses_weekly = direct_expenses_weekly + commission_cost_weekly
        total_expenses_monthly = total_expenses_weekly * 4.33

        net_weekly = gross_weekly - total_expenses_weekly
        net_monthly = net_weekly * 4.33
        effective_hourly = (net_weekly / hours_per_week) if hours_per_week > 0 else 0.0

        # Lookup city benchmark estimate
        match = self.benchmarks[
            (self.benchmarks["city"].str.lower() == city.lower())
            & (self.benchmarks["category"].str.lower() == category.lower())
        ]
        if match.empty:
            match = self.benchmarks[self.benchmarks["category"].str.lower() == category.lower()]

        benchmark_hourly: Optional[float] = None
        benchmark_note = "No city benchmark available for this category."
        fair_pay_status = "Unavailable"
        deviation_pct = 0.0

        if not match.empty:
            benchmark_hourly = float(match.iloc[0]["estimated_net_hourly_inr"])
            benchmark_note = str(match.iloc[0]["benchmark_note"])
            deviation_pct = round(((effective_hourly - benchmark_hourly) / benchmark_hourly) * 100.0, 1)
            if effective_hourly < benchmark_hourly * 0.90:
                fair_pay_status = "Below Benchmark"
            elif effective_hourly > benchmark_hourly * 1.12:
                fair_pay_status = "Above Benchmark"
            else:
                fair_pay_status = "Fair Pay"

        # What-If projection curve for 15 to 70 weekly hours
        # Assumes fixed weekly costs (internet, equipment, base maintenance) remain constant while fuel & commissions scale with hours
        base_hours = max(hours_per_week, 1.0)
        what_if_series = []
        for h in [15, 25, 35, 45, 55, 65]:
            scale = h / base_hours
            proj_gross = gross_weekly * scale
            proj_commission = proj_gross * (platform_commission_pct / 100.0)
            proj_variable = fuel_weekly * scale
            proj_fixed = vehicle_maintenance_weekly + internet_mobile_weekly + equipment_weekly + other_expenses_weekly
            proj_expenses = proj_commission + proj_variable + proj_fixed
            proj_net = proj_gross - proj_expenses
            proj_hourly = proj_net / h
            what_if_series.append(
                {
                    "hours_per_week": h,
                    "gross_weekly_inr": round(proj_gross, 0),
                    "total_expenses_weekly_inr": round(proj_expenses, 0),
                    "net_weekly_inr": round(proj_net, 0),
                    "net_monthly_inr": round(proj_net * 4.33, 0),
                    "effective_hourly_inr": round(proj_hourly, 1),
                }
            )

        return {
            "category": category,
            "city": city,
            "hours_per_week": hours_per_week,
            "experience_months": experience_months,
            "gross_weekly_inr": round(gross_weekly, 2),
            "gross_monthly_inr": round(gross_monthly, 2),
            "total_expenses_weekly_inr": round(total_expenses_weekly, 2),
            "total_expenses_monthly_inr": round(total_expenses_monthly, 2),
            "net_weekly_inr": round(net_weekly, 2),
            "net_monthly_inr": round(net_monthly, 2),
            "effective_hourly_inr": round(effective_hourly, 2),
            "expense_breakdown_weekly": {
                "fuel": round(fuel_weekly, 2),
                "vehicle_maintenance": round(vehicle_maintenance_weekly, 2),
                "internet_mobile": round(internet_mobile_weekly, 2),
                "platform_commission": round(commission_cost_weekly, 2),
                "equipment": round(equipment_weekly, 2),
                "other": round(other_expenses_weekly, 2),
            },
            "fair_pay_indicator": {
                "status": fair_pay_status,
                "estimated_local_hourly_benchmark_inr": benchmark_hourly,
                "deviation_pct": deviation_pct,
                "is_estimate_only": True,
                "label": "Estimated Local Benchmark (Not a Verified Statutory Wage)",
                "note": benchmark_note,
                "last_updated": DATASET_LAST_UPDATED,
            },
            "transparent_formulas": {
                "gross_weekly": "avg_daily_tasks × working_days_per_week × avg_earnings_per_task",
                "commission_cost": "gross_weekly × (platform_commission_pct / 100)",
                "total_expenses_weekly": "fuel + vehicle_maintenance + internet_mobile + equipment + other + commission_cost",
                "net_weekly": "gross_weekly - total_expenses_weekly",
                "monthly_multiplier": "weekly × 4.33 weeks/month",
                "effective_hourly": "net_weekly / hours_per_week",
            },
            "what_if_projection": what_if_series,
        }
