# prep_data.py
# Spark data-preparation job for the cloud analytics service.
#
# What it does
#   1. Reads a dataset in Parquet, CSV or JSON format (local path or s3://...).
#   2. Computes data measures with Spark: rows, columns, column types, missing values,
#      distinct values (approximate), min / max / mean / stddev, dataset size on storage.
#   3. Applies the selected preparation operations:
#        --drop-duplicates         remove duplicate rows
#        --handle-missing drop|mean|none   drop rows with nulls, or fill with column mean
#        --filter "<sql expr>"     keep only rows matching a SQL expression
#        --rename old:new,old2:new2   rename columns
#   4. Writes the prepared data (Parquet) and a summary (JSON) to the output location.
#
# Example (on an EMR cluster, via spark-submit):
#   spark-submit prep_data.py \
#       --input  s3://BUCKET/parquet/ \
#       --output s3://BUCKET/results/prep/ \
#       --drop-duplicates --handle-missing drop --filter "lepton_pt > 0"

import argparse
import json
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser(description="Spark data preparation job")
    p.add_argument("--input", required=True, help="input Parquet path (local or s3://)")
    p.add_argument("--output", required=True, help="output folder (local or s3://)")
    p.add_argument("--format", default="parquet", choices=["parquet", "csv", "json"],
                   help="format of the input dataset")
    p.add_argument("--no-header", action="store_true",
                   help="CSV only: the file has no header row (columns become _c0, _c1, ...)")
    p.add_argument("--drop-duplicates", action="store_true")
    p.add_argument("--handle-missing", choices=["none", "drop", "mean"], default="none")
    p.add_argument("--filter", default=None, help='SQL expression, e.g. "lepton_pt > 0"')
    p.add_argument("--rename", default=None, help="old:new,old2:new2")
    p.add_argument("--skip-save-data", action="store_true",
                   help="only compute the summary, do not write the prepared dataset")
    return p.parse_args()


def dataset_size_bytes(spark, path):
    """Total size of the files under `path`, read through the Hadoop file system API."""
    jvm = spark._jvm
    hconf = spark._jsc.hadoopConfiguration()
    hpath = jvm.org.apache.hadoop.fs.Path(path)
    fs = hpath.getFileSystem(hconf)
    return int(fs.getContentSummary(hpath).getLength())


def measures(df):
    """Compute the data measures in as few Spark passes as possible."""
    cols = df.columns
    numeric = [f.name for f in df.schema.fields
               if f.dataType.typeName() in ("integer", "long", "short", "byte", "float", "double")]

    aggs = [F.count(F.lit(1)).alias("__rows__")]
    for c in cols:
        aggs.append(F.sum(F.col(c).isNull().cast("int")).alias(f"null__{c}"))
        aggs.append(F.approx_count_distinct(c).alias(f"distinct__{c}"))
    for c in numeric:
        aggs += [F.min(c).alias(f"min__{c}"), F.max(c).alias(f"max__{c}"),
                 F.mean(c).alias(f"mean__{c}"), F.stddev(c).alias(f"std__{c}")]
    row = df.agg(*aggs).first().asDict()

    n = row["__rows__"]
    per_column = []
    for f in df.schema.fields:
        c = f.name
        entry = {
            "column": c,
            "type": f.dataType.simpleString(),
            "missing": int(row[f"null__{c}"] or 0),
            "missing_pct": round(100.0 * (row[f"null__{c}"] or 0) / n, 4) if n else 0.0,
            "distinct_approx": int(row[f"distinct__{c}"]),
        }
        if c in numeric:
            entry.update({"min": row[f"min__{c}"], "max": row[f"max__{c}"],
                          "mean": row[f"mean__{c}"], "stddev": row[f"std__{c}"]})
        per_column.append(entry)
    return {"rows": int(n), "columns": len(cols), "per_column": per_column}


def main():
    args = parse_args()
    spark = SparkSession.builder.appName("prep_data").getOrCreate()
    t0 = time.time()
    timings = {}

    if args.format == "parquet":
        df = spark.read.parquet(args.input)
    elif args.format == "csv":
        df = (spark.read.option("header", not args.no_header)
              .option("inferSchema", True).csv(args.input))
    else:
        df = spark.read.json(args.input)

    # ---- 1) measures of the raw data
    t = time.time()
    raw_stats = measures(df)
    raw_stats["size_bytes_on_storage"] = dataset_size_bytes(spark, args.input)
    timings["measures_raw_s"] = round(time.time() - t, 2)

    # ---- 2) preparation operations
    operations = []
    rows_before = raw_stats["rows"]

    if args.drop_duplicates:
        t = time.time()
        df = df.dropDuplicates()
        n = df.count()
        operations.append({"operation": "drop_duplicates", "rows_after": n,
                           "rows_removed": rows_before - n,
                           "seconds": round(time.time() - t, 2)})
        rows_before = n

    if args.handle_missing == "drop":
        t = time.time()
        df = df.dropna()
        n = df.count()
        operations.append({"operation": "handle_missing_drop", "rows_after": n,
                           "rows_removed": rows_before - n,
                           "seconds": round(time.time() - t, 2)})
        rows_before = n
    elif args.handle_missing == "mean":
        t = time.time()
        numeric = [f.name for f in df.schema.fields
                   if f.dataType.typeName() in ("float", "double")]
        means = df.agg(*[F.mean(c).alias(c) for c in numeric]).first().asDict()
        df = df.fillna({c: v for c, v in means.items() if v is not None})
        operations.append({"operation": "handle_missing_mean", "columns_filled": len(numeric),
                           "seconds": round(time.time() - t, 2)})

    if args.filter:
        t = time.time()
        df = df.filter(args.filter)
        n = df.count()
        operations.append({"operation": "filter", "expression": args.filter, "rows_after": n,
                           "rows_removed": rows_before - n,
                           "seconds": round(time.time() - t, 2)})
        rows_before = n

    if args.rename:
        t = time.time()
        pairs = [p.split(":") for p in args.rename.split(",") if ":" in p]
        for old, new in pairs:
            df = df.withColumnRenamed(old.strip(), new.strip())
        operations.append({"operation": "rename", "renamed": {o.strip(): n_.strip() for o, n_ in pairs},
                           "seconds": round(time.time() - t, 2)})

    # ---- 3) measures of the prepared data + save
    t = time.time()
    prepared_stats = measures(df)
    timings["measures_prepared_s"] = round(time.time() - t, 2)

    out = args.output.rstrip("/")
    if not args.skip_save_data:
        t = time.time()
        df.write.mode("overwrite").parquet(out + "/prepared_data")
        timings["write_prepared_s"] = round(time.time() - t, 2)

    timings["total_s"] = round(time.time() - t0, 2)
    summary = {
        "input": args.input,
        "output": out,
        "spark_version": spark.version,
        "raw": raw_stats,
        "operations": operations,
        "prepared": prepared_stats,
        "timings": timings,
    }
    spark.createDataFrame([(json.dumps(summary, default=str),)], ["json"]) \
        .coalesce(1).write.mode("overwrite").text(out + "/summary")

    print("rows (raw)      :", raw_stats["rows"])
    print("columns         :", raw_stats["columns"])
    print("rows (prepared) :", prepared_stats["rows"])
    print("operations      :", [o["operation"] for o in operations])
    print("timings         :", timings)
    spark.stop()


if __name__ == "__main__":
    main()
