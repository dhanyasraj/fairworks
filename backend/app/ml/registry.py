"""Centralized ML Engine Registry for FairWork AI."""

from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.ml.datasets import ensure_datasets_exist
from app.ml.fairness_evaluator import evaluate_fairness
from app.ml.gig_calculator import GigEarningsCalculator
from app.ml.job_fraud_model import JobFraudDetector
from app.ml.salary_model import SalaryPredictorEngine


class MLRegistry:
    def __init__(self):
        self.dataset_paths: dict[str, Path] = {}
        self.job_detector: Optional[JobFraudDetector] = None
        self.salary_engine: Optional[SalaryPredictorEngine] = None
        self.gig_calculator: Optional[GigEarningsCalculator] = None
        self.initialized: bool = False

    def initialize(self) -> None:
        self.dataset_paths = ensure_datasets_exist(settings.DATA_DIR)
        self.job_detector = JobFraudDetector(settings.MODEL_DIR)
        self.job_detector.load_or_train(self.dataset_paths["job_fraud"])

        self.salary_engine = SalaryPredictorEngine(settings.MODEL_DIR)
        self.salary_engine.load_or_train(self.dataset_paths["salary"])

        self.gig_calculator = GigEarningsCalculator(self.dataset_paths["gig"])
        self.initialized = True

    def get_fairness_report(
        self,
        mae_gap_warn: float = 0.25,
        mae_gap_fail: float = 0.50,
        parity_warn: float = 0.08,
        parity_fail: float = 0.15,
    ) -> dict:
        if not self.initialized:
            self.initialize()
        return evaluate_fairness(
            self.salary_engine.eval_path,
            mae_gap_warn=mae_gap_warn,
            mae_gap_fail=mae_gap_fail,
            parity_warn=parity_warn,
            parity_fail=parity_fail,
        )


ml_registry = MLRegistry()
