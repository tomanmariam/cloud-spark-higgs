# convert_higgs.py
# Converts the UCI HIGGS dataset (HIGGS.csv.gz, no header, 11M rows, 29 columns)
# into many Parquet files, reading the CSV in chunks so memory use stays small.
#
# Usage (from the folder that contains HIGGS.csv.gz and parquet_out):
#     python convert_higgs.py            -> full conversion
#     python convert_higgs.py test       -> converts only the first chunk (quick check)

import os
import sys
import time

import pandas as pd

# ---------------------------------------------------------------- settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "HIGGS.csv.gz")
OUTPUT_DIR = os.path.join(BASE_DIR, "parquet_out")
CHUNK_SIZE = 500_000          # rows per chunk -> about 22 files for 11M rows

# Column order follows the UCI page: label, 21 low-level features, 7 high-level.
COLUMN_NAMES = [
    "label",
    "lepton_pt", "lepton_eta", "lepton_phi",
    "missing_energy_magnitude", "missing_energy_phi",
    "jet1_pt", "jet1_eta", "jet1_phi", "jet1_btag",
    "jet2_pt", "jet2_eta", "jet2_phi", "jet2_btag",
    "jet3_pt", "jet3_eta", "jet3_phi", "jet3_btag",
    "jet4_pt", "jet4_eta", "jet4_phi", "jet4_btag",
    "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb",
]

# Storage types: label as a small integer, features as float32 (halves size).
# float32 keeps ~7 significant digits, enough for this analysis; mention it in the report.
DTYPES = {name: "float32" for name in COLUMN_NAMES}
DTYPES["label"] = "int8"

TEST_MODE = len(sys.argv) > 1 and sys.argv[1].lower() == "test"

# ---------------------------------------------------------------- checks
assert len(COLUMN_NAMES) == 29, f"expected 29 column names, got {len(COLUMN_NAMES)}"
if not os.path.exists(INPUT_FILE):
    sys.exit(f"Input file not found: {INPUT_FILE}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- conversion
start = time.time()
total_rows = 0
chunks_written = 0

reader = pd.read_csv(
    INPUT_FILE,
    names=COLUMN_NAMES,      # the file has no header row
    header=None,
    chunksize=CHUNK_SIZE,
    compression="gzip",
)

for number, chunk in enumerate(reader):
    chunk = chunk.astype(DTYPES)
    out_path = os.path.join(OUTPUT_DIR, f"part_{number:03d}.parquet")
    chunk.to_parquet(out_path, engine="pyarrow", index=False)

    total_rows += len(chunk)
    chunks_written += 1
    elapsed = time.time() - start
    print(f"chunk {number:03d} written: {len(chunk):,} rows "
          f"(total {total_rows:,}) after {elapsed:,.0f}s")

    if TEST_MODE:
        print("test mode: stopping after the first chunk")
        break

# ---------------------------------------------------------------- summary
duration = time.time() - start
size_bytes = sum(
    os.path.getsize(os.path.join(OUTPUT_DIR, f))
    for f in os.listdir(OUTPUT_DIR) if f.endswith(".parquet")
)
print("-" * 50)
print(f"chunks written : {chunks_written}")
print(f"total rows     : {total_rows:,}")
print(f"output size    : {size_bytes / 1024**3:.2f} GB")
print(f"duration       : {duration / 60:.1f} minutes ({duration:,.0f} s)")