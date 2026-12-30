import duckdb

con = duckdb.connect()
print("=== ASOS SCHEMA ===")
print(con.sql("DESCRIBE SELECT * FROM read_parquet('data/raw/asos_digital_experiments_dataset.parquet')").df())
print("\n=== ASOS SAMPLE ROWS ===")
print(con.sql("SELECT * FROM read_parquet('data/raw/asos_digital_experiments_dataset.parquet') LIMIT 5").df())
print("\n=== CRITEO SCHEMA ===")
print(con.sql("DESCRIBE SELECT * FROM read_csv_auto('data/raw/criteo-research-uplift-v2.1.csv.gz', sample_size=10000)").df())
