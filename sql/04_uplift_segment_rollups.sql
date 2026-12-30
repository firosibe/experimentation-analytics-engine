-- sql/04_uplift_segment_rollups.sql
-- Full-scale (13.98M rows) uplift segment rollup across deciles of top visit drivers
-- (f0, f2, f8, f9) with window-based cumulative incremental gains and Wald standard errors.

SET memory_limit = '4GB';
SET threads = 4;
SET preserve_insertion_order = false;

COPY (
    WITH raw_users AS (
        SELECT f0, f2, f8, f9, treatment, exposure, visit, conversion
        FROM read_parquet('data/raw/criteo_uplift_v2_1.parquet')
    ),
    binned AS (
        SELECT 'f0' AS segment_feature, NTILE(10) OVER (ORDER BY f0) AS decile,
               treatment, exposure, visit, conversion FROM raw_users
        UNION ALL
        SELECT 'f2' AS segment_feature, NTILE(10) OVER (ORDER BY f2) AS decile,
               treatment, exposure, visit, conversion FROM raw_users
        UNION ALL
        SELECT 'f8' AS segment_feature, NTILE(10) OVER (ORDER BY f8) AS decile,
               treatment, exposure, visit, conversion FROM raw_users
        UNION ALL
        SELECT 'f9' AS segment_feature, NTILE(10) OVER (ORDER BY f9) AS decile,
               treatment, exposure, visit, conversion FROM raw_users
    ),
    segment_stats AS (
        SELECT
            segment_feature,
            decile,
            COUNT(*) AS total_users,
            SUM(CASE WHEN treatment = 1 THEN 1 ELSE 0 END) AS n_treat,
            SUM(CASE WHEN treatment = 0 THEN 1 ELSE 0 END) AS n_ctrl,
            AVG(CASE WHEN treatment = 1 THEN exposure END) AS treat_exposure_rate,
            AVG(CASE WHEN treatment = 1 THEN visit END) AS visit_rate_t,
            AVG(CASE WHEN treatment = 0 THEN visit END) AS visit_rate_c,
            AVG(CASE WHEN treatment = 1 THEN conversion END) AS conv_rate_t,
            AVG(CASE WHEN treatment = 0 THEN conversion END) AS conv_rate_c
        FROM binned
        GROUP BY segment_feature, decile
    ),
    uplift_calc AS (
        SELECT
            *,
            (visit_rate_t - visit_rate_c) AS visit_uplift,
            SQRT(
                (visit_rate_t * (1.0 - visit_rate_t)) / NULLIF(n_treat, 0) +
                (visit_rate_c * (1.0 - visit_rate_c)) / NULLIF(n_ctrl, 0)
            ) AS visit_uplift_se,
            (conv_rate_t - conv_rate_c) AS conv_uplift,
            SQRT(
                (conv_rate_t * (1.0 - conv_rate_t)) / NULLIF(n_treat, 0) +
                (conv_rate_c * (1.0 - conv_rate_c)) / NULLIF(n_ctrl, 0)
            ) AS conv_uplift_se,
            (visit_rate_t - visit_rate_c) * total_users AS est_incremental_visits,
            (conv_rate_t - conv_rate_c) * total_users AS est_incremental_conversions
        FROM segment_stats
    )
    SELECT
        *,
        ROW_NUMBER() OVER (PARTITION BY segment_feature ORDER BY visit_uplift DESC) AS uplift_rank,
        SUM(est_incremental_visits) OVER (
            PARTITION BY segment_feature
            ORDER BY visit_uplift DESC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cum_incremental_visits,
        SUM(total_users) OVER (
            PARTITION BY segment_feature
            ORDER BY visit_uplift DESC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) * 1.0 / SUM(total_users) OVER (PARTITION BY segment_feature) AS cum_population_targeted
    FROM uplift_calc
    ORDER BY segment_feature, decile
)
TO 'data/processed/criteo_uplift_segments.parquet' (FORMAT PARQUET);
