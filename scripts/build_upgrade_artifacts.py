"""Builds offline Parquet artifacts for ASOS Portfolio Audit and Criteo Qini/Profit Policy."""

from pathlib import Path
import sys
import time

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from stats_engine import (
    build_uplift_policy_table,
    check_srm,
    evaluate_profit_curve,
    evaluate_sequential_trajectory,
)

DATA_DIR = Path("data/processed")


def build_asos_portfolio_audit(alpha: float = 0.05) -> pd.DataFrame:
    print("1/2 Running portfolio-wide ASOS decision-flip & SRM audit...")
    t0 = time.perf_counter()
    df = pd.read_parquet(DATA_DIR / "asos_digital_experiments_dataset.parquet")
    df = df.dropna(
        subset=["time_since_start", "count_c", "count_t", "mean_c", "mean_t", "variance_c", "variance_t"]
    )
    df = df[(df["count_c"] > 0) & (df["count_t"] > 0)].copy()

    rows = []
    for (exp_id, var_id, met_id), grp in df.groupby(["experiment_id", "variant_id", "metric_id"], sort=True):
        if len(grp) < 2:
            continue
        traj = evaluate_sequential_trajectory(
            grp,
            mean_c_col="mean_c",
            var_c_col="variance_c",
            n_c_col="count_c",
            mean_t_col="mean_t",
            var_t_col="variance_t",
            n_t_col="count_t",
            time_col="time_since_start",
            tau_sq=None,
            alpha=alpha,
        )
        n_steps = len(traj)
        final = traj.iloc[-1]
        naive_ever = bool(traj["fixed_reject"].any())
        fixed_final = bool(traj["fixed_reject"].iloc[-1])
        msprt_ever = bool(traj["msprt_reject"].any())

        msprt_first = int(np.argmax(traj["msprt_reject"].values)) + 1 if msprt_ever else np.nan
        steps_saved = float(n_steps - msprt_first) if msprt_ever else np.nan

        srm_50 = check_srm([final["count_c"], final["count_t"]], [0.5, 0.5], alpha=0.001)

        rows.append(
            {
                "experiment_id": str(exp_id),
                "variant_id": int(var_id),
                "metric_id": int(met_id),
                "n_checkpoints": n_steps,
                "final_count_c": float(final["count_c"]),
                "final_count_t": float(final["count_t"]),
                "observed_treat_share": float(srm_50.observed_ratios[1]),
                "final_delta": float(final["delta"]),
                "final_p_fixed": float(final["p_fixed"]),
                "final_p_av": float(final["p_av_running"]),
                "naive_ever_sig": naive_ever,
                "fixed_final_sig": fixed_final,
                "msprt_ever_sig": msprt_ever,
                "decision_flip_peeking_only": bool(naive_ever and not msprt_ever),
                "decision_flip_peeking_vs_final": bool(naive_ever and not fixed_final),
                "msprt_first_reject_step": msprt_first,
                "checkpoints_saved_msprt": steps_saved,
                "srm_50_50_flagged": bool(srm_50.srm_detected),
                "srm_50_50_p": float(srm_50.p_value),
            }
        )

    audit = pd.DataFrame(rows)
    out_path = DATA_DIR / "asos_portfolio_audit.parquet"
    audit.to_parquet(out_path, index=False)
    print(f"    Saved {out_path} ({len(audit)} trajectories) in {time.perf_counter() - t0:.1f}s")
    return audit


def build_criteo_uplift_policy() -> tuple[pd.DataFrame, float]:
    print("2/2 Training Criteo HistGBC T-Learner & building 20-bin Qini / Profit policy table...")
    t0 = time.perf_counter()
    samp = pd.read_parquet(DATA_DIR / "criteo_cuped_sample.parquet")
    feature_cols = [f"f{i}" for i in range(12)] + ["f0_x_f8", "f2_x_f9"]
    X = samp[feature_cols].values.astype(float)
    t = samp["treatment"].values.astype(int)
    c = samp["conversion"].values.astype(int)
    e = samp["exposure"].values.astype(int)

    strat = t * 2 + c
    X_tr, X_te, t_tr, t_te, c_tr, c_te, _, e_te = train_test_split(
        X, t, c, e, test_size=0.40, random_state=42, stratify=strat
    )

    m_treat = HistGradientBoostingClassifier(
        max_depth=4, max_iter=80, learning_rate=0.05, random_state=42
    ).fit(X_tr[t_tr == 1], c_tr[t_tr == 1])
    m_ctrl = HistGradientBoostingClassifier(
        max_depth=4, max_iter=80, learning_rate=0.05, random_state=42
    ).fit(X_tr[t_tr == 0], c_tr[t_tr == 0])

    pred_uplift = m_treat.predict_proba(X_te)[:, 1] - m_ctrl.predict_proba(X_te)[:, 1]
    policy_df, auuc = build_uplift_policy_table(pred_uplift, t_te, c_te, e_te, n_bins=20)
    policy_df["test_n_users"] = len(X_te)

    out_path = DATA_DIR / "criteo_uplift_policy.parquet"
    policy_df.to_parquet(out_path, index=False)
    print(f"    Saved {out_path} (held-out N={len(X_te):,}, AUUC={auuc:+.1f} conv/1M) in {time.perf_counter() - t0:.1f}s")
    return policy_df, auuc


def main() -> None:
    audit = build_asos_portfolio_audit()
    pol, auuc = build_criteo_uplift_policy()
    _, default_prof = evaluate_profit_curve(pol, margin_per_conversion=50.0, cost_per_exposure=0.50)

    n_exps = audit["experiment_id"].nunique()
    n_variants = audit.groupby(["experiment_id", "variant_id"]).ngroups
    n_traj = len(audit)
    n_naive = int(audit["naive_ever_sig"].sum())
    n_msprt = int(audit["msprt_ever_sig"].sum())
    n_flips_msprt = int(audit["decision_flip_peeking_only"].sum())
    n_flips_final = int(audit["decision_flip_peeking_vs_final"].sum())
    med_saved = float(audit["checkpoints_saved_msprt"].dropna().median()) if n_msprt > 0 else 0.0
    n_srm = int(audit.groupby(["experiment_id", "variant_id"])["srm_50_50_flagged"].any().sum())

    print("\n" + "=" * 70)
    print("EXACT MEASURED NUMBERS FOR YOUR README EXECUTIVE MEMO")
    print("=" * 70)
    print(f"ASOS Scope: {n_exps} experiments | {n_variants} variants | {n_traj} KPI trajectories")
    print(f"ASOS Naive Peeking Ever Sig (p<0.05): {n_naive} / {n_traj}")
    print(f"ASOS Always-Valid mSPRT Sig (p<=0.05): {n_msprt} / {n_traj}")
    print(f"ASOS Peeking Decision Flips (Naive Sig -> mSPRT Null): {n_flips_msprt}")
    print(f"ASOS Peeking Reversals (Naive Sig Early -> Final Null): {n_flips_final}")
    print(f"ASOS Median Checkpoints Saved on Confirmed mSPRT Winners: {med_saved:.1f}")
    print(f"ASOS Variants Flagged by 50/50 SRM Check (alpha=0.001): {n_srm} / {n_variants}")
    print(f"\nCriteo Held-Out AUUC: {auuc:+.1f} excess conversions per 1M users")
    print(
        f"Criteo Profit Policy ($50 margin, $0.50/exposure): Top {default_prof.optimal_target_pct:.0f}% -> "
        f"${default_prof.max_profit_per_1m:,.0f}/1M vs Treat-All ${default_prof.treat_all_profit_per_1m:,.0f}/1M "
        f"(+${default_prof.incremental_profit_vs_treat_all:,.0f}/1M gain)"
    )


if __name__ == "__main__":
    main()
