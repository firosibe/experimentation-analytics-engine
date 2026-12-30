"""Sample Ratio Mismatch (SRM) chi-square goodness-of-fit diagnostics."""

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    chi2_stat: float
    p_value: float
    alpha: float
    srm_detected: bool
    total_n: int
    observed_counts: list[int]
    expected_counts: list[float]
    observed_ratios: list[float]
    expected_ratios: list[float]


def check_srm(
    observed_counts: Sequence[int | float],
    expected_ratios: Sequence[float],
    alpha: float = 0.001,
) -> SRMResult:
    """Run a chi-square goodness-of-fit test for Sample Ratio Mismatch (SRM)."""
    obs = np.asarray(observed_counts, dtype=float)
    ratios = np.asarray(expected_ratios, dtype=float)

    if obs.ndim != 1 or ratios.ndim != 1 or len(obs) != len(ratios):
        raise ValueError("observed_counts and expected_ratios must be 1D sequences of equal length.")
    if len(obs) < 2:
        raise ValueError("SRM check requires at least 2 experiment arms.")
    if np.any(obs < 0) or np.any(ratios <= 0):
        raise ValueError("Counts must be non-negative and expected ratios must be strictly positive.")

    total_n = float(obs.sum())
    if total_n <= 0:
        raise ValueError("Total observed count must be strictly positive.")

    norm_ratios = ratios / ratios.sum()
    expected = total_n * norm_ratios
    chi2_stat, p_val = stats.chisquare(f_obs=obs, f_exp=expected)

    return SRMResult(
        chi2_stat=float(chi2_stat),
        p_value=float(p_val),
        alpha=float(alpha),
        srm_detected=bool(p_val < alpha),
        total_n=int(round(total_n)),
        observed_counts=[int(round(x)) for x in obs],
        expected_counts=[float(x) for x in expected],
        observed_ratios=[float(x / total_n) for x in obs],
        expected_ratios=[float(x) for x in norm_ratios],
    )
