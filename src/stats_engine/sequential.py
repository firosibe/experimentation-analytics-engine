"""Always-valid sequential testing (mSPRT) and ASOS daily checkpoint replay engine."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class CheckpointEval:
    delta: float
    se: float
    z_fixed: float
    p_fixed: float
    log_lambda: float
    lambda_stat: float
    p_av_inst: float
    ci_fixed_low: float
    ci_fixed_high: float
    ci_av_low: float
    ci_av_high: float


def evaluate_msprt_checkpoint(
    mean_c: float,
    var_c: float,
    n_c: float,
    mean_t: float,
    var_t: float,
    n_t: float,
    tau_sq: float,
    alpha: float = 0.05,
) -> CheckpointEval:
    """Evaluate fixed-horizon Welch Z-test and always-valid normal mSPRT at a single checkpoint."""
    if tau_sq <= 0.0:
        raise ValueError("Mixing variance tau_sq must be strictly positive.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1.")

    delta = float(mean_t - mean_c)
    V = float(var_c / n_c + var_t / n_t) if (n_c > 0 and n_t > 0) else 0.0
    if V <= 0.0:
        return CheckpointEval(delta, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, delta, delta, delta, delta)

    se = float(np.sqrt(V))
    z_fixed = delta / se
    p_fixed = float(2.0 * stats.norm.sf(abs(z_fixed)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    log_lam = float(0.5 * np.log(V / (V + tau_sq)) + (tau_sq * (delta**2)) / (2.0 * V * (V + tau_sq)))
    lam = float(np.exp(min(log_lam, 700.0)))
    p_av_inst = float(min(1.0, np.exp(-log_lam)))

    radius_av = float(
        np.sqrt((V * (V + tau_sq) / tau_sq) * (2.0 * np.log(1.0 / alpha) + np.log((V + tau_sq) / V)))
    )

    return CheckpointEval(
        delta=delta,
        se=se,
        z_fixed=float(z_fixed),
        p_fixed=p_fixed,
        log_lambda=log_lam,
        lambda_stat=lam,
        p_av_inst=p_av_inst,
        ci_fixed_low=float(delta - z_crit * se),
        ci_fixed_high=float(delta + z_crit * se),
        ci_av_low=float(delta - radius_av),
        ci_av_high=float(delta + radius_av),
    )


def evaluate_sequential_trajectory(
    df: pd.DataFrame,
    mean_c_col: str,
    var_c_col: str,
    n_c_col: str,
    mean_t_col: str,
    var_t_col: str,
    n_t_col: str,
    time_col: str,
    tau_sq: float | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Evaluate an ordered sequence of cumulative checkpoints (e.g., one ASOS experiment-metric).
    If tau_sq is None, defaults to a unit-scaled mixing variance based on initial control variance.
    """
    ordered = df.sort_values(time_col).copy().reset_index(drop=True)
    if tau_sq is None:
        init_var = float(max(ordered[var_c_col].iloc[0], 1e-8))
        tau_sq = (0.05**2) * init_var

    rows = []
    running_p_av = 1.0
    for rec in ordered.itertuples(index=False):
        res = evaluate_msprt_checkpoint(
            mean_c=getattr(rec, mean_c_col),
            var_c=getattr(rec, var_c_col),
            n_c=getattr(rec, n_c_col),
            mean_t=getattr(rec, mean_t_col),
            var_t=getattr(rec, var_t_col),
            n_t=getattr(rec, n_t_col),
            tau_sq=tau_sq,
            alpha=alpha,
        )
        running_p_av = min(running_p_av, res.p_av_inst)
        rows.append(
            {
                "delta": res.delta,
                "se": res.se,
                "z_fixed": res.z_fixed,
                "p_fixed": res.p_fixed,
                "lambda_stat": res.lambda_stat,
                "p_av_inst": res.p_av_inst,
                "p_av_running": running_p_av,
                "ci_fixed_low": res.ci_fixed_low,
                "ci_fixed_high": res.ci_fixed_high,
                "ci_av_low": res.ci_av_low,
                "ci_av_high": res.ci_av_high,
                "fixed_reject": res.p_fixed < alpha,
                "msprt_reject": running_p_av <= alpha,
            }
        )

    out = pd.concat([ordered, pd.DataFrame(rows)], axis=1)
    out["tau_sq_used"] = tau_sq
    return out
