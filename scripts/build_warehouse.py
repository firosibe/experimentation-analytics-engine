"""Orchestrates DuckDB warehouse SQL scripts and stages lightweight Parquet artifacts."""

from pathlib import Path
import shutil
import time
import duckdb

SQL_FILES = [
    Path("sql/01_ingest_and_stage.sql"),
    Path("sql/02_srm_and_cohort_diagnostics.sql"),
    Path("sql/03_pre_experiment_covariate_joins.sql"),
    Path("sql/04_uplift_segment_rollups.sql"),
]


def run_warehouse() -> None:
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/tmp_spill").mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    for sql_path in SQL_FILES:
        start = time.perf_counter()
        print(f"Running {sql_path} ...")
        con.execute(sql_path.read_text(encoding="utf-8"))
        print(f"  Completed in {time.perf_counter() - start:.1f}s")

    asos_raw = Path("data/raw/asos_digital_experiments_dataset.parquet")
    asos_proc = Path("data/processed/asos_digital_experiments_dataset.parquet")
    if asos_raw.exists():
        shutil.copy2(asos_raw, asos_proc)
        print(f"Copied ASOS dataset to {asos_proc} ({asos_proc.stat().st_size / (1024 * 1024):.2f} MB)")
    else:
        print(f"WARNING: {asos_raw} not found. Run Phase 2 download commands first.")

    print("\nProcessed artifacts ready for Git & Streamlit Cloud:")
    for p in sorted(Path("data/processed").glob("*.parquet")):
        print(f"  {p.name:48s} {p.stat().st_size / (1024 * 1024):6.2f} MB")


if __name__ == "__main__":
    run_warehouse()
