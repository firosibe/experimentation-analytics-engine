"""Uplift evaluation: Qini / AUUC curves and unit-economics profit targeting policy."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProfitPolicySummary:
    optimal_target_pct: float
    max_profit_per_1m: float
    treat_all_profit_per_1m: float
    incremental_profit_vs_treat_all: float
    auuc_excess_per_1m: float


def _trapezoid_area(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def build_uplift_policy_table(
    pred_uplift: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    exposure: np.ndarray,
    n_bins: int = 20,
) -> tuple[pd.DataFrame, float]:
    """
    Rank held-out users by predicted uplift into equal-sized bins, computing
    empirical CATE, cumulative incremental outcomes per 1M users, random baseline,
    cumulative ad exposures per 1M users, and AUUC (excess area above random).
    """
    df = pd.DataFrame(
        {
            "pred_uplift": np.asarray(pred_uplift, dtype=float),
            "treatment": np.asarray(treatment, dtype=int),
            "outcome": np.asarray(outcome, dtype=float),
            "exposure": np.asarray(exposure, dtype=float),
        }
    ).sort_values("pred_uplift", ascending=False).reset_index(drop=True)

    df["bin"] = pd.qcut(df.index, q=n_bins, labels=False) + 1

    overall_ate = float(
        df.loc[df["treatment"] == 1, "outcome"].mean()
        - df.loc[df["treatment"] == 0, "outcome"].mean()
    )

    rows = []
    cum_users = 0
    total_users = len(df)
    for b, grp in df.groupby("bin", sort=True):
        t_mask = grp["treatment"] == 1
        c_mask = grp["treatment"] == 0
        nt = int(t_mask.sum())
        nc = int(c_mask.sum())
        rt = float(grp.loc[t_mask, "outcome"].mean()) if nt > 0 else 0.0
        rc = float(grp.loc[c_mask, "outcome"].mean()) if nc > 0 else 0.0
        exp_t = float(grp.loc[t_mask, "exposure"].mean()) if nt > 0 else 0.0
        cate = rt - rc
        cum_users += len(grp)
        rows.append(
            {
                "bin": int(b),
                "pop_targeted_pct": (cum_users / total_users) * 100.0,
                "bin_share": len(grp) / total_users,
                "n_treat": nt,
                "n_ctrl": nc,
                "treat_outcome_rate": rt,
                "ctrl_outcome_rate": rc,
                "observed_uplift": cate,
                "treat_exposure_rate": exp_t,
            }
        )

    pol = pd.DataFrame(rows)
    pol["cum_inc_outcomes_per_1m"] = (pol["observed_uplift"] * pol["bin_share"] * 1_000_000.0).cumsum()
    pol["cum_exposures_per_1m"] = (pol["treat_exposure_rate"] * pol["bin_share"] * 1_000_000.0).cumsum()
    pol["random_baseline_per_1m"] = (pol["pop_targeted_pct"] / 100.0) * overall_ate * 1_000_000.0

    x = np.concatenate([[0.0], pol["pop_targeted_pct"].values / 100.0])
    y_mod = np.concatenate([[0.0], pol["cum_inc_outcomes_per_1m"].values])
    y_rnd = np.concatenate([[0.0], pol["random_baseline_per_1m"].values])
    auuc = _trapezoid_area(y_mod - y_rnd, x)

    pol["auuc_excess_per_1m"] = auuc
    return pol, auuc


def evaluate_profit_curve(
    policy_df: pd.DataFrame,
    margin_per_conversion: float,
    cost_per_exposure: float,
) -> tuple[pd.DataFrame, ProfitPolicySummary]:
    """Apply unit economics to a precomputed uplift policy table to find the optimal targeting cutoff."""
    df = policy_df.copy()
    df["expected_profit_per_1m"] = (
        margin_per_conversion * df["cum_inc_outcomes_per_1m"]
        - cost_per_exposure * df["cum_exposures_per_1m"]
    )
    df["random_profit_per_1m"] = (
        margin_per_conversion * df["random_baseline_per_1m"]
        - cost_per_exposure * (df["pop_targeted_pct"] / 100.0) * float(df["cum_exposures_per_1m"].iloc[-1])
    )

    best_idx = int(df["expected_profit_per_1m"].idxmax())
    best_row = df.loc[best_idx]
    best_profit = float(best_row["expected_profit_per_1m"])
    treat_all_profit = float(df["expected_profit_per_1m"].iloc[-1])

    if best_profit <= 0.0:
        opt_pct = 0.0
        max_profit = 0.0
    else:
        opt_pct = float(best_row["pop_targeted_pct"])
        max_profit = best_profit

    summary = ProfitPolicySummary(
        optimal_target_pct=opt_pct,
        max_profit_per_1m=max_profit,
        treat_all_profit_per_1m=treat_all_profit,
        incremental_profit_vs_treat_all=max_profit - treat_all_profit,
        auuc_excess_per_1m=float(df["auuc_excess_per_1m"].iloc[0]),
    )
    return df, summary
