"""Unit tests and Monte Carlo A/A calibration proofs for src/stats_engine."""

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge

from stats_engine import (
    build_uplift_policy_table,
    check_srm,
    cupac_crossfit_adjust,
    cuped_adjust,
    delta_method_ratio_test,
    evaluate_msprt_checkpoint,
    evaluate_profit_curve,
)


def test_srm_detects_skew_and_passes_clean_split() -> None:
    clean = check_srm([50_120, 49_880], [0.5, 0.5], alpha=0.001)
    assert not clean.srm_detected
    assert clean.p_value > 0.1

    broken = check_srm([846_000, 154_000], [0.85, 0.15], alpha=0.001)
    assert broken.srm_detected
    assert broken.p_value < 1e-20


def test_delta_method_aa_calibration_vs_naive_binomial() -> None:
    """Verify Delta Method stays ~5% under clustered visits while naive binomial inflates FPR."""
    rng = np.random.default_rng(42)
    n_sims = 1000
    n_users = 800
    fp_delta = 0
    fp_naive = 0

    for _ in range(n_sims):
        vis_c = rng.negative_binomial(2, 0.3, size=n_users) + 1
        conv_c = rng.binomial(vis_c, rng.beta(2, 18, size=n_users))

        vis_t = rng.negative_binomial(2, 0.3, size=n_users) + 1
        conv_t = rng.binomial(vis_t, rng.beta(2, 18, size=n_users))

        res = delta_method_ratio_test(conv_c, vis_c, conv_t, vis_t, alpha=0.05)
        if res.p_value < 0.05:
            fp_delta += 1

        pc = conv_c.sum() / vis_c.sum()
        pt = conv_t.sum() / vis_t.sum()
        p_pool = (conv_c.sum() + conv_t.sum()) / (vis_c.sum() + vis_t.sum())
        se_naive = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / vis_c.sum() + 1.0 / vis_t.sum()))
        if 2.0 * stats.norm.sf(abs((pt - pc) / se_naive)) < 0.05:
            fp_naive += 1

    fpr_delta = fp_delta / n_sims
    fpr_naive = fp_naive / n_sims
    assert 0.03 <= fpr_delta <= 0.07, f"Delta Method FPR out of range: {fpr_delta:.4f}"
    assert fpr_naive > 0.08, f"Expected naive binomial inflation on clustered data, got {fpr_naive:.4f}"


def test_msprt_sequential_aa_calibration_vs_naive_peeking() -> None:
    """Verify mSPRT holds 30-day peeking FPR <= 0.05 while naive peeking inflates severely."""
    rng = np.random.default_rng(42)
    n_sims = 3000
    n_days = 30
    daily_n = 500
    alpha = 0.05
    tau_sq = 0.01

    xc_bar = rng.normal(0.0, 1.0 / np.sqrt(daily_n), size=(n_sims, n_days))
    xt_bar = rng.normal(0.0, 1.0 / np.sqrt(daily_n), size=(n_sims, n_days))

    cum_days = np.arange(1, n_days + 1)[None, :]
    cum_n = cum_days * daily_n
    cum_mc = np.cumsum(xc_bar, axis=1) / cum_days
    cum_mt = np.cumsum(xt_bar, axis=1) / cum_days

    V = 2.0 / cum_n
    delta = cum_mt - cum_mc

    p_naive = 2.0 * stats.norm.sf(np.abs(delta) / np.sqrt(V))
    fpr_naive_peek = float(np.mean(np.any(p_naive < alpha, axis=1)))
    fpr_fixed = float(np.mean(p_naive[:, -1] < alpha))

    log_lam = 0.5 * np.log(V / (V + tau_sq)) + (tau_sq * (delta**2)) / (2.0 * V * (V + tau_sq))
    p_av_running = np.minimum.accumulate(np.minimum(1.0, np.exp(-log_lam)), axis=1)
    fpr_msprt = float(np.mean(p_av_running[:, -1] <= alpha))

    scalar = evaluate_msprt_checkpoint(
        cum_mc[0, -1], 1.0, cum_n[0, -1], cum_mt[0, -1], 1.0, cum_n[0, -1], tau_sq, alpha
    )
    assert np.isclose(scalar.log_lambda, log_lam[0, -1], atol=1e-10)

    assert 0.035 <= fpr_fixed <= 0.065
    assert fpr_naive_peek > 0.22, f"Expected severe peeking inflation, got {fpr_naive_peek:.4f}"
    assert fpr_msprt <= 0.05, f"mSPRT violated always-valid bound: {fpr_msprt:.4f}"


def test_cuped_and_crossfit_cupac_aa_calibration_and_variance_reduction() -> None:
    """Verify CUPED & 5-fold CUPAC keep A/A FPR calibrated while cutting SE substantially."""
    rng = np.random.default_rng(123)
    n_sims = 300
    n_obs = 600
    n_features = 25
    beta_true = np.zeros(n_features)
    beta_true[:5] = 0.9

    fp_cuped = 0
    fp_cupac = 0
    vr_cupac_list = []

    for i in range(n_sims):
        X = rng.normal(0.0, 1.0, size=(n_obs, n_features))
        t = rng.binomial(1, 0.5, size=n_obs)
        y = X @ beta_true + rng.normal(0.0, 1.0, size=n_obs)

        res_cuped = cuped_adjust(y, X[:, 0], t, alpha=0.05)
        res_cupac = cupac_crossfit_adjust(
            y, X, t, estimator=Ridge(alpha=5.0), n_splits=5, alpha=0.05, random_state=i
        )

        if res_cuped.p_value_adj < 0.05:
            fp_cuped += 1
        if res_cupac.p_value_adj < 0.05:
            fp_cupac += 1
        vr_cupac_list.append(res_cupac.variance_reduction_pct)

    assert 0.02 <= (fp_cuped / n_sims) <= 0.08
    assert 0.02 <= (fp_cupac / n_sims) <= 0.08
    assert float(np.mean(vr_cupac_list)) > 60.0


def test_uplift_qini_and_profit_policy() -> None:
    """Verify Qini AUUC is positive and profit policy beats treat-all when uplift is heterogeneous."""
    rng = np.random.default_rng(7)
    n = 10_000
    score = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 0.5, size=n)
    true_lift = np.where(score > 0.5, 0.08, -0.01)
    p_conv = np.clip(0.05 + t * true_lift, 0.001, 0.999)
    y = rng.binomial(1, p_conv)
    e = np.where(t == 1, 1, 0)

    pol, auuc = build_uplift_policy_table(score, t, y, e, n_bins=10)
    _, summary = evaluate_profit_curve(pol, margin_per_conversion=100.0, cost_per_exposure=1.0)
    assert auuc > 0.0
    assert 10.0 <= summary.optimal_target_pct <= 50.0
    assert summary.max_profit_per_1m > summary.treat_all_profit_per_1m
