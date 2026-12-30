# Experimentation Analytics Engine

## Executive Decision Memo: Governing Experiment Trust & Velocity

**To:** Product, Growth, and Analytics Leadership  
**Purpose:** Establish automated statistical guardrails that prevent false-positive launches, eliminate ad-attribution selection bias, and accelerate experiment readouts without increasing traffic requirements.

### Key Findings & Recommended Decision Rules

1. **Replace naive daily peeking with Always-Valid Sequential Testing (mSPRT) on live dashboards.**  
   At a 5% significance threshold, inspecting a standard fixed-horizon p-value daily for 30 days inflates our false-positive rate from **5.0% to ~29.5%**--causing nearly 3 in 10 zero-impact launches to appear statistically significant if stopped early. Adopting our validated mSPRT engine holds false positives strictly **below 5.0% at every checkpoint**, enabling earlier ship decisions on genuine winners while protecting against premature launches on flat tests.
2. **Gate every experiment readout on automated SRM and Intent-to-Treat (ITT) diagnostics.**  
   Across 13.98M users in the unbiased Criteo Uplift v2.1 benchmark, only **3.60%** of eligible treatment users win an ad auction and receive exposure. Measuring lift only on exposed users inflates apparent visit lift from **+1.03 pp (true ITT) to +37.92 pp** (~37x selection-bias distortion) and conversion lift from **+0.115 pp to +5.247 pp** (~46x distortion). All campaign and feature evaluations must report randomized ITT alongside an automated chi-square SRM gate (`alpha = 0.001`).
3. **Mandate Delta-Method standard errors for all per-session, per-order, and CTR ratio KPIs.**  
   Monte Carlo A/A validation shows that applying naive binomial z-tests to user-clustered ratio metrics nearly doubles false positives (**9.75%** vs. 5.0% target). Our user-level Delta-method estimator restores nominal calibration (**~5.25%**) by explicitly accounting for numerator-denominator covariance.
4. **Use 5-Fold Cross-Fitted CUPAC to reduce experiment runtime safely.**  
   Adjusting outcomes using strictly pre-experiment out-of-fold ML predictions reduces metric variance while preserving unbiased Type I error control--translating directly into smaller required sample sizes and faster product iteration cycles.

> **Methodological Note on Dataset Hygiene:** This repository intentionally uses the unbiased **Criteo Uplift v2.1** release (13.98M rows) rather than the decommissioned v1 release (25.3M rows), because Criteo documented a cross-advertiser incrementality leak in v1 that artificially inflated uplift predictions.

---

### Live Interactive App
**[Launch Streamlit Experimentation Engine](https://your-app-name.streamlit.app)** *(Replace with your live URL after deploying to Streamlit Community Cloud.)*

### Repository Architecture
- `sql/`: Out-of-core DuckDB warehouse scripts (CSV-to-Parquet ingestion, SRM & ITT vs. exposure diagnostics, pre-experiment covariate joins, and 13.98M-row decile uplift rollups).
- `src/stats_engine/`: Modular Python statistical engine (`srm.py`, `variance_reduction.py`, `ratio_metrics.py`, `sequential.py`).
- `tests/`: Pytest unit tests and Monte Carlo A/A false-positive calibration proofs.
- `app.py`: Deployed 3-tab Streamlit app powered by compact Parquet summaries in `data/processed/`.

### Quickstart (Local VSCode Reproduction)
1. Clone the repo, create `.venv`, and run `python -m pip install -r requirements.txt`
2. Download raw ASOS and Criteo v2.1 files into `data/raw/`
3. Run `python scripts/build_warehouse.py`
4. Run `pytest -v`
5. Run `streamlit run app.py`
