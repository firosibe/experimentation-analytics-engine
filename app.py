"""Interactive Stakeholder App for experimentation-analytics-engine."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from stats_engine import (
    check_srm,
    cupac_crossfit_adjust,
    cuped_adjust,
    delta_method_ratio_test,
    evaluate_profit_curve,
    evaluate_sequential_trajectory,
)

st.set_page_config(
    page_title="Experimentation Analytics Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("data/processed")

ASOS_COL_MAP = {
    "experiment_id": "experiment_id",
    "variant_id": "variant_id",
    "metric_id": "metric_id",
    "time_since_start": "time_since_start",
    "count_c": "count_c",
    "count_t": "count_t",
    "mean_c": "mean_c",
    "mean_t": "mean_t",
    "variance_c": "variance_c",
    "variance_t": "variance_t",
}


@st.cache_data
def load_parquet(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


st.title("Experimentation Analytics Engine")
st.caption(
    "Always-valid sequential testing & portfolio audit (ASOS Digital Experiments) "
    "+ DuckDB warehouse rollups, CUPED/CUPAC & profit-optimal uplift targeting (Criteo v2.1, 13.98M users)."
)

tab1, tab2, tab3 = st.tabs(
    [
        "1. ASOS Portfolio Audit & Replay",
        "2. Peeking vs. mSPRT Simulator",
        "3. Criteo Diagnostics, Uplift & Profit Policy",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: ASOS PORTFOLIO-WIDE DECISION-FLIP AUDIT & EXPERIMENT REPLAY
# ---------------------------------------------------------------------------
with tab1:
    audit_df = load_parquet("asos_portfolio_audit.parquet")
    asos_df = load_parquet("asos_digital_experiments_dataset.parquet")

    if not audit_df.empty:
        st.subheader("Portfolio-Wide ASOS Decision-Flip Audit (All Real Experiments x 4 KPIs)")
        n_exps = int(audit_df["experiment_id"].nunique())
        n_traj = len(audit_df)
        n_naive = int(audit_df["naive_ever_sig"].sum())
        n_msprt = int(audit_df["msprt_ever_sig"].sum())
        n_flips = int(audit_df["decision_flip_peeking_only"].sum())
        med_saved = float(audit_df["checkpoints_saved_msprt"].dropna().median()) if n_msprt > 0 else 0.0

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Experiments / KPI Paths", f"{n_exps} / {n_traj}")
        a2.metric("Naive Peeking Calls", f"{n_naive}", f"{n_naive / n_traj * 100:.1f}% of paths")
        a3.metric("mSPRT Valid Calls", f"{n_msprt}", f"{n_msprt / n_traj * 100:.1f}% of paths")
        a4.metric("Peeking Decision Flips", f"{n_flips}", "Naive Ship -> mSPRT Null")
        a5.metric("Median Checkpoints Saved", f"{med_saved:.1f}", "On confirmed mSPRT winners")

        with st.expander("Inspect Decision-Flip Trajectories (Naive Peeking Called Ship, mSPRT Protected)"):
            flips = audit_df[audit_df["decision_flip_peeking_only"]].sort_values("final_p_av")
            st.dataframe(
                flips[
                    [
                        "experiment_id",
                        "variant_id",
                        "metric_id",
                        "n_checkpoints",
                        "final_delta",
                        "final_p_fixed",
                        "final_p_av",
                        "observed_treat_share",
                    ]
                ],
                use_container_width=True,
            )
        st.divider()

    st.subheader("Interactive Experiment Replay")
    if asos_df.empty:
        st.warning("ASOS Parquet not found in data/processed/. Run scripts/build_warehouse.py.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        exp_col = ASOS_COL_MAP["experiment_id"]
        var_col = ASOS_COL_MAP["variant_id"]
        met_col = ASOS_COL_MAP["metric_id"]

        exp_choice = c1.selectbox("Experiment ID", sorted(asos_df[exp_col].unique()))
        sub_exp = asos_df[asos_df[exp_col] == exp_choice]
        var_choice = c2.selectbox("Variant ID", sorted(sub_exp[var_col].unique()))
        sub_var = sub_exp[sub_exp[var_col] == var_choice]
        met_choice = c3.selectbox("KPI / Metric ID", sorted(sub_var[met_col].unique()))
        alpha = c4.slider("Alpha", 0.01, 0.10, 0.05, 0.01)
        expected_treat_share = c5.number_input(
            "Expected Treatment Share", min_value=0.05, max_value=0.95, value=0.50, step=0.05
        )

        tau_scale = st.slider(
            "mSPRT Mixing Prior Scale (fraction of baseline SD)",
            min_value=0.01,
            max_value=0.25,
            value=0.05,
            step=0.01,
            help="Controls stopping speed without affecting Type I error validity.",
        )

        traj_raw = sub_var[sub_var[met_col] == met_choice].dropna().copy()
        init_var_c = float(max(traj_raw[ASOS_COL_MAP["variance_c"]].iloc[0], 1e-8))
        tau_sq = (tau_scale**2) * init_var_c

        traj = evaluate_sequential_trajectory(
            traj_raw,
            mean_c_col=ASOS_COL_MAP["mean_c"],
            var_c_col=ASOS_COL_MAP["variance_c"],
            n_c_col=ASOS_COL_MAP["count_c"],
            mean_t_col=ASOS_COL_MAP["mean_t"],
            var_t_col=ASOS_COL_MAP["variance_t"],
            n_t_col=ASOS_COL_MAP["count_t"],
            time_col=ASOS_COL_MAP["time_since_start"],
            tau_sq=tau_sq,
            alpha=alpha,
        )

        final_row = traj.iloc[-1]
        srm_res = check_srm(
            [final_row[ASOS_COL_MAP["count_c"]], final_row[ASOS_COL_MAP["count_t"]]],
            [1.0 - expected_treat_share, expected_treat_share],
            alpha=0.001,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Observed Lift", f"{final_row['delta']:+.5f}")
        m2.metric("Fixed-Horizon Final p", f"{final_row['p_fixed']:.4f}")
        m3.metric("Always-Valid mSPRT p", f"{final_row['p_av_running']:.4f}")
        m4.metric(
            f"SRM vs {int(round((1 - expected_treat_share) * 100))}/{int(round(expected_treat_share * 100))}",
            "FLAGGED" if srm_res.srm_detected else "PASS",
            f"obs T={srm_res.observed_ratios[1] * 100:.2f}%, p={srm_res.p_value:.4g}",
        )

        col_l, col_r = st.columns(2)
        t_vals = traj[ASOS_COL_MAP["time_since_start"]]

        with col_l:
            fig_p = go.Figure()
            fig_p.add_trace(
                go.Scatter(
                    x=t_vals, y=traj["p_fixed"], name="Naive Fixed-Horizon p-value",
                    line=dict(color="#D93025", dash="dash"),
                )
            )
            fig_p.add_trace(
                go.Scatter(
                    x=t_vals, y=traj["p_av_running"], name="Always-Valid mSPRT p-value",
                    line=dict(color="#1A73E8", width=3),
                )
            )
            fig_p.add_hline(y=alpha, line_dash="dot", line_color="#575B5F", annotation_text=f"alpha = {alpha}")
            fig_p.update_layout(
                title="Sequential p-Value Trajectory", xaxis_title="Checkpoint",
                yaxis_title="p-value", yaxis_range=[0, 1.02], template="plotly_white",
            )
            st.plotly_chart(fig_p, use_container_width=True)

        with col_r:
            fig_ci = go.Figure()
            fig_ci.add_trace(go.Scatter(x=t_vals, y=traj["ci_av_high"], line=dict(width=0), showlegend=False))
            fig_ci.add_trace(
                go.Scatter(
                    x=t_vals, y=traj["ci_av_low"], fill="tonexty", fillcolor="rgba(26,115,232,0.18)",
                    line=dict(width=0), name="Always-Valid Confidence Sequence",
                )
            )
            fig_ci.add_trace(
                go.Scatter(x=t_vals, y=traj["delta"], line=dict(color="#1A73E8", width=2.5), name="Observed Effect")
            )
            fig_ci.add_hline(y=0.0, line_dash="dot", line_color="#111111")
            fig_ci.update_layout(
                title="Always-Valid Confidence Sequence Over Time",
                xaxis_title="Checkpoint", yaxis_title="Treatment Effect", template="plotly_white",
            )
            st.plotly_chart(fig_ci, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: INTERACTIVE PEEKING VS. mSPRT SIMULATOR
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Live Peeking Penalty Simulator")
    s1, s2, s3, s4 = st.columns(4)
    true_effect = s1.slider("True Treatment Effect (SD units)", 0.0, 0.15, 0.0, 0.01)
    n_days = s2.slider("Daily Checkpoints", 7, 60, 30, 1)
    daily_n = s3.slider("Daily Users per Arm", 200, 2000, 500, 100)
    n_sims = s4.slider("Monte Carlo Runs", 500, 3000, 1500, 500)

    rng = np.random.default_rng(2026)
    xc = rng.normal(0.0, 1.0 / np.sqrt(daily_n), size=(n_sims, n_days))
    xt = rng.normal(true_effect, 1.0 / np.sqrt(daily_n), size=(n_sims, n_days))
    days = np.arange(1, n_days + 1)[None, :]
    cum_mc = np.cumsum(xc, axis=1) / days
    cum_mt = np.cumsum(xt, axis=1) / days
    V = 2.0 / (days * daily_n)
    delta = cum_mt - cum_mc

    p_fixed_all = 2.0 * stats.norm.sf(np.abs(delta) / np.sqrt(V))
    tau_sq_sim = 0.01
    log_lam = 0.5 * np.log(V / (V + tau_sq_sim)) + (tau_sq_sim * (delta**2)) / (2.0 * V * (V + tau_sq_sim))
    p_av_all = np.minimum.accumulate(np.minimum(1.0, np.exp(-log_lam)), axis=1)

    naive_rate = float(np.mean(np.any(p_fixed_all < 0.05, axis=1))) * 100.0
    fixed_rate = float(np.mean(p_fixed_all[:, -1] < 0.05)) * 100.0
    msprt_rate = float(np.mean(p_av_all[:, -1] <= 0.05)) * 100.0
    label = "False-Positive Rate (Null A/A)" if true_effect == 0.0 else "Statistical Power (True Effect)"

    k1, k2, k3 = st.columns(3)
    k1.metric(f"Naive Daily Peeking ({label})", f"{naive_rate:.2f}%")
    k2.metric(f"Fixed-Horizon Final Day ({label})", f"{fixed_rate:.2f}%")
    k3.metric(f"Always-Valid mSPRT ({label})", f"{msprt_rate:.2f}%")

    cum_naive = np.mean(np.maximum.accumulate(p_fixed_all < 0.05, axis=1), axis=0) * 100.0
    cum_msprt = np.mean(p_av_all <= 0.05, axis=0) * 100.0
    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Scatter(x=np.arange(1, n_days + 1), y=cum_naive, name="Naive Daily Peeking", line=dict(color="#D93025", width=3))
    )
    fig_sim.add_trace(
        go.Scatter(x=np.arange(1, n_days + 1), y=cum_msprt, name="Always-Valid mSPRT", line=dict(color="#1A73E8", width=3))
    )
    if true_effect == 0.0:
        fig_sim.add_hline(y=5.0, line_dash="dot", line_color="#575B5F", annotation_text="5.0% Alpha Ceiling")
    fig_sim.update_layout(
        title=f"Cumulative Rejection Rate Over {n_days} Daily Peeks",
        xaxis_title="Day", yaxis_title="Rejection Rate (%)", template="plotly_white",
    )
    st.plotly_chart(fig_sim, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: CRITEO DIAGNOSTICS, QINI -> PROFIT CURVE, CUPED/CUPAC & UPLIFT
# ---------------------------------------------------------------------------
with tab3:
    itt_df = load_parquet("criteo_itt_vs_exposure.parquet")
    bal_df = load_parquet("criteo_covariate_balance.parquet")
    seg_df = load_parquet("criteo_uplift_segments.parquet")
    samp_df = load_parquet("criteo_cuped_sample.parquet")
    pol_df = load_parquet("criteo_uplift_policy.parquet")

    if itt_df.empty:
        st.warning("Processed Criteo Parquet files missing. Run scripts/build_warehouse.py locally first.")
    else:
        st.subheader("1. Uplift Modeling -> Qini Curve -> Interactive Profit Targeting Policy")
        if pol_df.empty:
            st.warning("Run python scripts/build_upgrade_artifacts.py to generate criteo_uplift_policy.parquet.")
        else:
            p1, p2 = st.columns(2)
            margin_conv = p1.slider("Gross Margin per Incremental Conversion ($)", 10.0, 200.0, 50.0, 5.0)
            cost_exp = p2.slider("Media Cost per Ad Exposure ($)", 0.05, 5.00, 0.50, 0.05)

            prof_df, summary = evaluate_profit_curve(pol_df, margin_conv, cost_exp)
            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("Optimal Targeting Cutoff", f"Top {summary.optimal_target_pct:.0f}% of Users")
            pm2.metric("Expected Profit at Cutoff", f"${summary.max_profit_per_1m:,.0f} / 1M")
            pm3.metric("Treat-All Profit (100%)", f"${summary.treat_all_profit_per_1m:,.0f} / 1M")
            pm4.metric(
                "Targeting Gain vs Treat-All",
                f"+${summary.incremental_profit_vs_treat_all:,.0f} / 1M",
                f"AUUC = {summary.auuc_excess_per_1m:+.1f} conv/1M",
            )

            q_col, pr_col = st.columns(2)
            x_pct = np.concatenate([[0.0], prof_df["pop_targeted_pct"].values])

            with q_col:
                fig_q = go.Figure()
                fig_q.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=np.concatenate([[0.0], prof_df["cum_inc_outcomes_per_1m"].values]),
                        name="HistGBC T-Learner Uplift Policy",
                        line=dict(color="#1A73E8", width=3),
                    )
                )
                fig_q.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=np.concatenate([[0.0], prof_df["random_baseline_per_1m"].values]),
                        name="Random Targeting Baseline",
                        line=dict(color="#888888", dash="dash"),
                    )
                )
                fig_q.update_layout(
                    title="Qini / Cumulative Incremental Conversions (Held-Out Test Set)",
                    xaxis_title="% of Population Targeted",
                    yaxis_title="Incremental Conversions per 1M Users",
                    template="plotly_white",
                )
                st.plotly_chart(fig_q, use_container_width=True)

            with pr_col:
                fig_pr = go.Figure()
                fig_pr.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=np.concatenate([[0.0], prof_df["expected_profit_per_1m"].values]),
                        name="Model Targeting Profit",
                        line=dict(color="#188038", width=3),
                    )
                )
                fig_pr.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=np.concatenate([[0.0], prof_df["random_profit_per_1m"].values]),
                        name="Random Targeting Profit",
                        line=dict(color="#888888", dash="dash"),
                    )
                )
                fig_pr.add_vline(
                    x=summary.optimal_target_pct,
                    line_dash="dot",
                    line_color="#188038",
                    annotation_text=f"Optimal: {summary.optimal_target_pct:.0f}%",
                )
                fig_pr.add_hline(y=0.0, line_color="#111111", line_width=1)
                fig_pr.update_layout(
                    title="Expected Incremental Profit Curve per 1M Users",
                    xaxis_title="% of Population Targeted",
                    yaxis_title="Expected Incremental Profit ($)",
                    template="plotly_white",
                )
                st.plotly_chart(fig_pr, use_container_width=True)

        st.divider()
        st.subheader("2. ITT Assignment vs. Effective Exposure Selection Bias (Full 13.98M Rows)")
        st.dataframe(itt_df, use_container_width=True)

        itt_only = itt_df[itt_df["analysis_type"] == "ITT_Assignment"]
        n_treat = int(itt_only.loc[itt_only["cohort_label"].str.startswith("Treatment"), "users"].iloc[0])
        n_ctrl = int(itt_only.loc[itt_only["cohort_label"].str.startswith("Control"), "users"].iloc[0])
        criteo_srm = check_srm([n_treat, n_ctrl], [0.85, 0.15], alpha=0.001)
        st.info(
            f"Criteo v2.1 SRM Check against 85/15 split: observed {criteo_srm.observed_ratios[0] * 100:.3f}% / "
            f"{criteo_srm.observed_ratios[1] * 100:.3f}%, chi2 = {criteo_srm.chi2_stat:.2f}, p = {criteo_srm.p_value:.4g}."
        )

        st.subheader("3. Full-Scale Uplift Segment Rollups (DuckDB NTILE Deciles)")
        feat_choice = st.selectbox("Select Segmentation Feature", sorted(seg_df["segment_feature"].unique()))
        f_seg = seg_df[seg_df["segment_feature"] == feat_choice]
        fig_u = go.Figure()
        fig_u.add_trace(
            go.Bar(
                x=f_seg["decile"],
                y=f_seg["visit_uplift"] * 100.0,
                error_y=dict(type="data", array=1.96 * f_seg["visit_uplift_se"] * 100.0),
                marker_color="#1A73E8",
            )
        )
        fig_u.update_layout(
            title=f"Incremental Visit Lift (pp) by {feat_choice} Decile (95% CI)",
            xaxis_title=f"{feat_choice} Decile", yaxis_title="Visit Uplift (pp)", template="plotly_white",
        )
        st.plotly_chart(fig_u, use_container_width=True)

        st.subheader("4. Delta-Method Ratio KPI & CUPED/CUPAC Variance Reduction (2% Sample, ~280k Users)")
        if not samp_df.empty:
            ctrl_mask = samp_df["treatment"] == 0
            treat_mask = samp_df["treatment"] == 1
            ratio_res = delta_method_ratio_test(
                num_c=samp_df.loc[ctrl_mask, "conversion"].values,
                den_c=samp_df.loc[ctrl_mask, "visit"].values,
                num_t=samp_df.loc[treat_mask, "conversion"].values,
                den_t=samp_df.loc[treat_mask, "visit"].values,
            )
            r1, r2, r3 = st.columns(3)
            r1.metric("Control Conv / Visit", f"{ratio_res.ratio_control * 100:.2f}%")
            r2.metric("Treatment Conv / Visit", f"{ratio_res.ratio_treatment * 100:.2f}%")
            r3.metric("Delta-Method Diff (p-value)", f"{ratio_res.diff * 100:+.2f} pp", f"p={ratio_res.p_value:.4f}")

            if st.button("Run CUPED vs. 5-Fold CUPAC on ~280k Criteo Sample"):
                with st.spinner("Fitting pooled CUPED and 5-fold cross-fitted CUPAC..."):
                    feature_cols = [f"f{i}" for i in range(12)] + ["f0_x_f8", "f2_x_f9"]
                    res_cuped = cuped_adjust(samp_df["visit"].values, samp_df["f0"].values, samp_df["treatment"].values)
                    res_cupac = cupac_crossfit_adjust(
                        samp_df["visit"].values, samp_df[feature_cols].values, samp_df["treatment"].values
                    )
                    comp = pd.DataFrame(
                        [
                            {
                                "Estimator": "Raw Welch Difference",
                                "ATE (pp)": res_cuped.ate_raw * 100,
                                "SE (pp)": res_cuped.se_raw * 100,
                                "Variance Reduction (%)": 0.0,
                            },
                            {
                                "Estimator": "CUPED (Single Covariate f0)",
                                "ATE (pp)": res_cuped.ate_adj * 100,
                                "SE (pp)": res_cuped.se_adj * 100,
                                "Variance Reduction (%)": res_cuped.variance_reduction_pct,
                            },
                            {
                                "Estimator": res_cupac.method,
                                "ATE (pp)": res_cupac.ate_adj * 100,
                                "SE (pp)": res_cupac.se_adj * 100,
                                "Variance Reduction (%)": res_cupac.variance_reduction_pct,
                            },
                        ]
                    )
                    st.dataframe(comp, use_container_width=True)

        st.subheader("5. Pre-Experiment Covariate Balance (SMD < 0.05)")
        st.dataframe(bal_df, use_container_width=True)
