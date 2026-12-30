"""CUPED and K-Fold Cross-Fitted CUPAC variance reduction estimators."""

from dataclasses import dataclass
import numpy as np
from scipy import stats
from sklearn.base import RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class VarianceReductionResult:
    method: str
    ate_raw: float
    se_raw: float
    p_value_raw: float
    ate_adj: float
    se_adj: float
    p_value_adj: float
    ci_adj: tuple[float, float]
    theta: float
    variance_reduction_pct: float
    sample_size_savings_pct: float


def _welch_inference(
    y: np.ndarray, treatment: np.ndarray, alpha: float
) -> tuple[float, float, float, tuple[float, float]]:
    y_t = y[treatment == 1]
    y_c = y[treatment == 0]
    ate = float(y_t.mean() - y_c.mean())
    se = float(np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c)))
    res = stats.ttest_ind(y_t, y_c, equal_var=False)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return ate, se, float(res.pvalue), (ate - z_crit * se, ate + z_crit * se)


def cuped_adjust(
    y: np.ndarray,
    x: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
) -> VarianceReductionResult:
    """Apply standard CUPED using a single pre-experiment covariate x and pooled theta."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)

    ate_raw, se_raw, p_raw, _ = _welch_inference(y_arr, t_arr, alpha)

    var_x = float(np.var(x_arr, ddof=1))
    theta = 0.0 if var_x <= 0.0 else float(np.cov(y_arr, x_arr, ddof=1)[0, 1] / var_x)
    y_adj = y_arr - theta * (x_arr - float(x_arr.mean()))

    ate_adj, se_adj, p_adj, ci_adj = _welch_inference(y_adj, t_arr, alpha)
    vr_pct = (1.0 - (se_adj**2) / (se_raw**2)) * 100.0 if se_raw > 0 else 0.0

    return VarianceReductionResult(
        method="CUPED",
        ate_raw=ate_raw,
        se_raw=se_raw,
        p_value_raw=p_raw,
        ate_adj=ate_adj,
        se_adj=se_adj,
        p_value_adj=p_adj,
        ci_adj=ci_adj,
        theta=theta,
        variance_reduction_pct=float(vr_pct),
        sample_size_savings_pct=float(max(0.0, vr_pct)),
    )


def cupac_crossfit_adjust(
    y: np.ndarray,
    X_pre: np.ndarray,
    treatment: np.ndarray,
    estimator: RegressorMixin | None = None,
    n_splits: int = 5,
    alpha: float = 0.05,
    random_state: int = 42,
) -> VarianceReductionResult:
    """
    Apply K-fold cross-fitted CUPAC.
    Generates strictly out-of-fold predictions from pre-experiment features X_pre
    and applies pooled CUPED adjustment to prevent residual overfitting bias.
    """
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X_pre, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)

    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)

    ate_raw, se_raw, p_raw, _ = _welch_inference(y_arr, t_arr, alpha)

    base_model = Ridge(alpha=10.0) if estimator is None else estimator
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros_like(y_arr, dtype=float)

    for train_idx, val_idx in kf.split(X_arr):
        model = clone(base_model)
        # Fit strictly on pre-experiment covariates (treatment is never an input feature)
        model.fit(X_arr[train_idx], y_arr[train_idx])
        oof_preds[val_idx] = model.predict(X_arr[val_idx])

    var_oof = float(np.var(oof_preds, ddof=1))
    theta = 0.0 if var_oof <= 0.0 else float(np.cov(y_arr, oof_preds, ddof=1)[0, 1] / var_oof)
    y_adj = y_arr - theta * (oof_preds - float(oof_preds.mean()))

    ate_adj, se_adj, p_adj, ci_adj = _welch_inference(y_adj, t_arr, alpha)
    vr_pct = (1.0 - (se_adj**2) / (se_raw**2)) * 100.0 if se_raw > 0 else 0.0

    return VarianceReductionResult(
        method=f"CUPAC ({n_splits}-Fold Cross-Fit)",
        ate_raw=ate_raw,
        se_raw=se_raw,
        p_value_raw=p_raw,
        ate_adj=ate_adj,
        se_adj=se_adj,
        p_value_adj=p_adj,
        ci_adj=ci_adj,
        theta=theta,
        variance_reduction_pct=float(vr_pct),
        sample_size_savings_pct=float(max(0.0, vr_pct)),
    )
