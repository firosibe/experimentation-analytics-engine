"""Delta-method variance estimation and two-sample Z-test for ratio KPIs (Deng et al., KDD 2018)."""

from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class RatioTestResult:
    ratio_control: float
    ratio_treatment: float
    diff: float
    relative_lift: float
    se_control: float
    se_treatment: float
    se_diff: float
    z_stat: float
    p_value: float
    ci_diff: tuple[float, float]


def _delta_arm_moments(
    numerator: np.ndarray,
    denominator: np.ndarray,
    bias_correction: bool = False,
) -> tuple[float, float]:
    """Compute ratio estimate and Delta-method sampling variance for one arm."""
    x = np.asarray(numerator, dtype=float)
    y = np.asarray(denominator, dtype=float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Numerator and denominator must have identical length >= 2.")

    n = len(x)
    mx = float(x.mean())
    my = float(y.mean())
    if my == 0.0:
        raise ValueError("Denominator mean cannot be zero.")

    vx = float(x.var(ddof=1))
    vy = float(y.var(ddof=1))
    cxy = float(np.cov(x, y, ddof=1)[0, 1])

    ratio = mx / my
    if bias_correction:
        # Second-order Taylor bias subtraction: E[Xbar/Ybar] - R ~= (mx*vy/my^3 - cxy/my^2) / n
        ratio -= (mx * vy / (my**3) - cxy / (my**2)) / n

    var_ratio = (vx / (my**2) + (mx**2 * vy) / (my**4) - 2.0 * mx * cxy / (my**3)) / n
    return float(ratio), float(max(var_ratio, 0.0))


def delta_method_ratio_test(
    num_c: np.ndarray,
    den_c: np.ndarray,
    num_t: np.ndarray,
    den_t: np.ndarray,
    alpha: float = 0.05,
    bias_correction: bool = False,
) -> RatioTestResult:
    """Two-sample Delta-method Z-test comparing ratio metrics R = sum(num)/sum(den) across arms."""
    r_c, var_c = _delta_arm_moments(num_c, den_c, bias_correction=bias_correction)
    r_t, var_t = _delta_arm_moments(num_t, den_t, bias_correction=bias_correction)

    diff = r_t - r_c
    se_diff = float(np.sqrt(var_c + var_t))
    z_stat = 0.0 if se_diff == 0.0 else float(diff / se_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    rel_lift = float(diff / r_c) if r_c != 0.0 else np.nan

    return RatioTestResult(
        ratio_control=r_c,
        ratio_treatment=r_t,
        diff=float(diff),
        relative_lift=rel_lift,
        se_control=float(np.sqrt(var_c)),
        se_treatment=float(np.sqrt(var_t)),
        se_diff=se_diff,
        z_stat=z_stat,
        p_value=p_val,
        ci_diff=(float(diff - z_crit * se_diff), float(diff + z_crit * se_diff)),
    )
