# verify_parquet.py
# Checks the Parquet output of convert_higgs.py:
# row count, column count/names, null values, label balance, file count and size.

import os

import pandas as pd
import pyarrow.parquet as pq

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "parquet_out")
EXPECTED_ROWS = 11_000_000
EXPECTED_COLUMNS = 29

files = sorted(f for f in os.listdir(OUTPUT_DIR) if f.endswith(".parquet"))
print(f"files found : {len(files)}")

# Row count from file metadata (fast, does not load the data).
rows = sum(pq.read_metadata(os.path.join(OUTPUT_DIR, f)).num_rows for f in files)
print(f"total rows  : {rows:,}  (expected {EXPECTED_ROWS:,})  "
      f"-> {'OK' if rows == EXPECTED_ROWS else 'MISMATCH'}")

schema = pq.read_schema(os.path.join(OUTPUT_DIR, files[0]))
print(f"columns     : {len(schema.names)}  (expected {EXPECTED_COLUMNS})  "
      f"-> {'OK' if len(schema.names) == EXPECTED_COLUMNS else 'MISMATCH'}")
print("names       :", schema.names)

# Load everything (about 1.3 GB as float32) for the content checks.
df = pd.read_parquet(OUTPUT_DIR)
print(f"loaded shape: {df.shape}")
print(f"null values : {int(df.isna().sum().sum())}  (UCI says none)")
print("label counts:")
print(df["label"].value_counts())
print("first rows:")
print(df.head())

size_gb = sum(os.path.getsize(os.path.join(OUTPUT_DIR, f)) for f in files) / 1024**3
print(f"total size  : {size_gb:.2f} GB")