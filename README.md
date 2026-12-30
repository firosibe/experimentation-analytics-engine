# Experimentation Analytics Engine

[![CI](https://github.com/firosibe/experimentation-analytics-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/firosibe/experimentation-analytics-engine/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-STREAMLIT-SUBDOMAIN.streamlit.app)

## Executive Decision Memo: Governing Experiment Trust & Velocity

**To:** Product, Growth, and Analytics Leadership  
**Purpose:** Establish automated statistical guardrails that prevent false-positive launches, eliminate ad-attribution selection bias, accelerate experiment readouts safely, and convert causal uplift into profit-maximizing targeting policies.

### Key Empirical Findings & Recommended Decision Rules

1. **Replace naive daily peeking with Always-Valid Sequential Testing (mSPRT) on live dashboards.**  
   Monte Carlo A/A validation shows daily peeking over 30 days inflates false positives from **5.0% to ~29.5%**. Auditing all **78 real ASOS experiments (99 variants, 381 KPI trajectories)** reveals naive daily peeking triggers **225** "Ship" alerts (59.1% of trajectories)--of which **120** reverse back to non-significant by the final checkpoint and **145** fail always-valid mSPRT protection. Meanwhile, mSPRT confirms **80** valid winners and reaches an anytime-valid stopping decision a median of **41.0 checkpoints earlier** than waiting for the full horizon.
2. **Convert Criteo uplift predictions into an interactive profit-maximizing targeting policy.**  
   A held-out `HistGradientBoostingClassifier` T-learner (N = 112,291 test users) achieves **+236.5 excess incremental conversions per 1M users (AUUC)** above random targeting. Under generous baseline unit economics ($50 margin/conversion, $0.50/exposure), broad targeting yields **$41,844/1M**; under tighter margin-to-cost regimes, the interactive Profit Curve in Tab 3 dynamically identifies the exact profit-maximizing audience cutoff where selective targeting outperforms Treat-All.
3. **Gate every experiment readout on automated SRM and Intent-to-Treat (ITT) diagnostics.**  
   Across 13.98M users in the unbiased Criteo Uplift v2.1 benchmark, only **3.60%** of eligible treatment users win an ad auction and receive exposure. Measuring lift on exposed users inflates apparent visit lift from **+1.03 pp (true ITT) to +37.92 pp** (~37x bias) and conversion lift from **+0.115 pp to +5.247 pp** (~46x bias). On the ASOS portfolio, **12 of 99** variants deviate from a default 50/50 split (`alpha = 0.001`), underscoring why SRM checks must be configurable to each experiment's planned allocation.
4. **Mandate user-level Delta-Method standard errors for ratio KPIs & 5-Fold Cross-Fitted CUPAC.**  
   Monte Carlo A/A simulations prove naive event-level binomial tests nearly double false positives (**9.75%** vs. 5.0% target), while user-level Delta-method standard errors restore nominal calibration (**~5.25%**). Five-fold cross-fitted CUPAC shrinks metric variance safely without overfitting bias.

> **Methodological Note on Dataset Hygiene:** This repository intentionally uses the unbiased **Criteo Uplift v2.1** release (13.98M rows) rather than the decommissioned v1 release (25.3M rows), because Criteo documented a cross-advertiser incrementality leak in v1 that artificially inflated uplift scores.

---

### Live Interactive App
**[Launch Streamlit Experimentation Engine]((https://experimentation-analytics-engine.streamlit.app/))** *(Audit all 381 real ASOS trajectories, simulate peeking vs. mSPRT live, and test unit-economics uplift targeting on Criteo.)*

### Repository Architecture
- `sql/`: Out-of-core DuckDB warehouse scripts (CSV-to-Parquet ingestion, SRM & ITT vs. exposure diagnostics, pre-experiment covariate joins, and 13.98M-row decile uplift rollups).
- `src/stats_engine/`: Tested Python package (`srm.py`, `variance_reduction.py`, `ratio_metrics.py`, `sequential.py`, `uplift.py`).
- `tests/`: Pytest unit tests & Monte Carlo A/A calibration proofs (automated on every push via GitHub Actions CI).
- `scripts/`: Reproducible DuckDB warehouse builder (`build_warehouse.py`) and offline audit/uplift builder (`build_upgrade_artifacts.py`).
- `app.py`: Deployed 3-tab Streamlit app backed by lightweight Parquet artifacts in `data/processed/`.
