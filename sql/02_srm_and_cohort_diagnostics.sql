-- sql/02_srm_and_cohort_diagnostics.sql
-- Produces SRM counts, ITT vs. Effective Exposure diagnostics, and Covariate Balance (SMD)
-- across the full Criteo Uplift v2.1 Parquet table.

SET memory_limit = '4GB';
SET threads = 4;
SET preserve_insertion_order = false;

COPY (
    WITH base AS (
        SELECT treatment, exposure, visit, conversion
        FROM read_parquet('data/raw/criteo_uplift_v2_1.parquet')
    ),
    itt_summary AS (
        SELECT
            'ITT_Assignment' AS analysis_type,
            CASE WHEN treatment = 1 THEN 'Treatment (Eligible)' ELSE 'Control (Holdout)' END AS cohort_label,
            COUNT(*) AS users,
            COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS traffic_share,
            AVG(exposure) AS exposure_rate,
            AVG(visit) AS visit_rate,
            AVG(conversion) AS conversion_rate,
            SUM(visit) AS total_visits,
            SUM(conversion) AS total_conversions
        FROM base
        GROUP BY treatment
    ),
    exposure_summary AS (
        SELECT
            'Effective_Exposure_Biased' AS analysis_type,
            CASE WHEN exposure = 1 THEN 'Exposed (Won Auction)' ELSE 'Unexposed (Control + Lost Bid)' END AS cohort_label,
            COUNT(*) AS users,
            COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS traffic_share,
            AVG(exposure) AS exposure_rate,
            AVG(visit) AS visit_rate,
            AVG(conversion) AS conversion_rate,
            SUM(visit) AS total_visits,
            SUM(conversion) AS total_conversions
        FROM base
        GROUP BY exposure
    ),
    combined AS (
        SELECT * FROM itt_summary
        UNION ALL
        SELECT * FROM exposure_summary
    )
    SELECT
        *,
        (MAX(visit_rate) OVER (PARTITION BY analysis_type)
         - MIN(visit_rate) OVER (PARTITION BY analysis_type)) * 100.0 AS visit_gap_pp,
        (MAX(conversion_rate) OVER (PARTITION BY analysis_type)
         - MIN(conversion_rate) OVER (PARTITION BY analysis_type)) * 100.0 AS conversion_gap_pp
    FROM combined
    ORDER BY analysis_type, cohort_label
)
TO 'data/processed/criteo_itt_vs_exposure.parquet' (FORMAT PARQUET);

COPY (
    WITH unpivoted AS (
        SELECT
            treatment,
            feature_name,
            feature_val
        FROM read_parquet('data/raw/criteo_uplift_v2_1.parquet')
        UNPIVOT (
            feature_val FOR feature_name IN (f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11)
        )
    ),
    arm_moments AS (
        SELECT
            feature_name,
            AVG(CASE WHEN treatment = 1 THEN feature_val END) AS mean_t,
            AVG(CASE WHEN treatment = 0 THEN feature_val END) AS mean_c,
            VAR_SAMP(CASE WHEN treatment = 1 THEN feature_val END) AS var_t,
            VAR_SAMP(CASE WHEN treatment = 0 THEN feature_val END) AS var_c
        FROM unpivoted
        GROUP BY feature_name
    )
    SELECT
        feature_name,
        mean_t,
        mean_c,
        SQRT((var_t + var_c) / 2.0) AS pooled_sd,
        (mean_t - mean_c) / NULLIF(SQRT((var_t + var_c) / 2.0), 0) AS smd,
        ABS((mean_t - mean_c) / NULLIF(SQRT((var_t + var_c) / 2.0), 0)) < 0.05 AS balance_pass
    FROM arm_moments
    ORDER BY ABS(smd) DESC
)
TO 'data/processed/criteo_covariate_balance.parquet' (FORMAT PARQUET);
