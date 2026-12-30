"""Core statistical engine for experimentation-analytics-engine."""

from .ratio_metrics import RatioTestResult, delta_method_ratio_test
from .sequential import CheckpointEval, evaluate_msprt_checkpoint, evaluate_sequential_trajectory
from .srm import SRMResult, check_srm
from .uplift import ProfitPolicySummary, build_uplift_policy_table, evaluate_profit_curve
from .variance_reduction import VarianceReductionResult, cupac_crossfit_adjust, cuped_adjust

__all__ = [
    "SRMResult",
    "check_srm",
    "VarianceReductionResult",
    "cuped_adjust",
    "cupac_crossfit_adjust",
    "RatioTestResult",
    "delta_method_ratio_test",
    "CheckpointEval",
    "evaluate_msprt_checkpoint",
    "evaluate_sequential_trajectory",
    "ProfitPolicySummary",
    "build_uplift_policy_table",
    "evaluate_profit_curve",
]
