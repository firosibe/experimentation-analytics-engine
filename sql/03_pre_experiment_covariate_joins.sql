-- sql/03_pre_experiment_covariate_joins.sql
-- Models a production warehouse join: assignment/outcome log joined onto strictly
-- pre-experiment covariates, plus deterministic 100-bucket user hashing and export of a
-- reproducible 2% sample (~280k users) for interactive CUPED/CUPAC and Delta-method demos.

SET memory_limit = '4GB';
SET threads = 4;
SET preserve_insertion_order = false;

COPY (
    WITH assignment_log AS (
        SELECT
            user_id,
            treatment,
            exposure,
            visit,
            conversion,
            ABS(HASH(user_id)) % 100 AS traffic_bucket
        FROM read_parquet('data/raw/criteo_uplift_v2_1.parquet')
    ),
    pre_experiment_covariates AS (
        SELECT
            user_id,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
            f0 * f8 AS f0_x_f8,
            f2 * f9 AS f2_x_f9
        FROM read_parquet('data/raw/criteo_uplift_v2_1.parquet')
    ),
    joined_mart AS (
        SELECT
            a.user_id,
            a.traffic_bucket,
            a.treatment,
            a.exposure,
            a.visit,
            a.conversion,
            p.f0, p.f1, p.f2, p.f3, p.f4, p.f5,
            p.f6, p.f7, p.f8, p.f9, p.f10, p.f11,
            p.f0_x_f8,
            p.f2_x_f9
        FROM assignment_log a
        INNER JOIN pre_experiment_covariates p
            ON a.user_id = p.user_id
    )
    SELECT *
    FROM joined_mart
    WHERE traffic_bucket IN (0, 1)
)
TO 'data/processed/criteo_cuped_sample.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
