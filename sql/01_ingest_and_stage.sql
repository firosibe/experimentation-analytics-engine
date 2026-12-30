-- sql/01_ingest_and_stage.sql
-- Out-of-core ingestion: converts Criteo compressed CSV into typed, ZSTD-compressed Parquet.

SET memory_limit = '4GB';
SET threads = 4;
SET preserve_insertion_order = false;
SET temp_directory = 'data/tmp_spill';

COPY (
    SELECT
        ROW_NUMBER() OVER () AS user_id,
        CAST(f0 AS FLOAT) AS f0,
        CAST(f1 AS FLOAT) AS f1,
        CAST(f2 AS FLOAT) AS f2,
        CAST(f3 AS FLOAT) AS f3,
        CAST(f4 AS FLOAT) AS f4,
        CAST(f5 AS FLOAT) AS f5,
        CAST(f6 AS FLOAT) AS f6,
        CAST(f7 AS FLOAT) AS f7,
        CAST(f8 AS FLOAT) AS f8,
        CAST(f9 AS FLOAT) AS f9,
        CAST(f10 AS FLOAT) AS f10,
        CAST(f11 AS FLOAT) AS f11,
        CAST(treatment AS UTINYINT) AS treatment,
        CAST(exposure AS UTINYINT) AS exposure,
        CAST(visit AS UTINYINT) AS visit,
        CAST(conversion AS UTINYINT) AS conversion
    FROM read_csv_auto('data/raw/criteo-research-uplift-v2.1.csv.gz', header = true)
)
TO 'data/raw/criteo_uplift_v2_1.parquet'
(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000);
