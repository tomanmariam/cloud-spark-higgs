# analytics_app.py
# Generic Spark analytics / machine-learning job used by the web application.
# Same algorithms as analytics.py (the frozen HIGGS benchmark script), but it works on any
# Parquet dataset: the label column is configurable and the features are the numeric columns.
#
# Tasks (--task):
#   rf           supervised   Random Forest classification (binary or multi-class)
#   kmeans       unsupervised K-Means clustering (label optional, used only for cluster purity)
#   correlation  feature analysis: Pearson correlation (with the label when there is one)
#   class_stats  group-by statistics: mean / stddev of every feature per class
#   naive_bayes  supervised   Naive Bayes; --model-type multinomial FAILS on negative features
#
# Example (spark-submit on EMR):
#   spark-submit analytics_app.py --task rf --input s3://BUCKET/results/jobs/J1/prep/prepared_data/ \
#       --output s3://BUCKET/results/jobs/J1/rf/ --label-col species

import argparse
import json
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, NaiveBayes
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.stat import Correlation

NUMERIC = ("integer", "long", "short", "byte", "float", "double", "decimal")
MAX_CLASSES = 20
NEEDS_LABEL = {"rf", "naive_bayes", "class_stats"}


def parse_args():
    p = argparse.ArgumentParser(description="Generic Spark analytics tasks")
    p.add_argument("--task", required=True,
                   choices=["rf", "kmeans", "correlation", "class_stats", "naive_bayes"])
    p.add_argument("--input", required=True, help="Parquet path (local or s3://)")
    p.add_argument("--output", required=True, help="output folder (local or s3://)")
    p.add_argument("--label-col", default="label", help="target column ('' = no label)")
    p.add_argument("--feature-cols", default="", help="comma separated; default = numeric columns")
    p.add_argument("--partitions", type=int, default=0)
    p.add_argument("--sample-fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-trees", type=int, default=50)
    p.add_argument("--max-depth", type=int, default=8)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--no-silhouette", action="store_true")
    p.add_argument("--model-type", default="multinomial", choices=["multinomial", "gaussian"])
    return p.parse_args()


def write_json(spark, obj, path):
    spark.createDataFrame([(json.dumps(obj, default=str),)], ["json"]) \
        .coalesce(1).write.mode("overwrite").text(path)


def executor_count(spark):
    try:
        return int(spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size()) - 1
    except Exception:
        return None


def fail(spark, message):
    print("ERROR:", message, file=sys.stderr)
    spark.stop()
    sys.exit(message)


def index_labels(spark, data):
    """Map the label values to 0..K-1 so that any categorical numeric target works."""
    values = [r[0] for r in data.select("label").distinct().orderBy("label").collect()]
    if len(values) < 2:
        fail(spark, "The label column has fewer than 2 distinct values.")
    if len(values) > MAX_CLASSES:
        fail(spark, f"The label column has {len(values)} distinct values; classification needs a "
                    f"categorical target with at most {MAX_CLASSES} classes. Choose another "
                    f"target or use k-means / correlation instead.")
    if values != [float(i) for i in range(len(values))]:
        mapping = F.create_map([F.lit(x) for i, v in enumerate(values) for x in (v, float(i))])
        data = data.withColumn("label", mapping[F.col("label")])
    return data, values


def evaluate(pred, n_classes):
    out = {}
    out["accuracy"] = MulticlassClassificationEvaluator(
        labelCol="label", metricName="accuracy").evaluate(pred)
    if n_classes == 2:
        out["auc"] = BinaryClassificationEvaluator(
            labelCol="label", metricName="areaUnderROC").evaluate(pred)
    else:
        out["f1"] = MulticlassClassificationEvaluator(
            labelCol="label", metricName="f1").evaluate(pred)
    return out


def main():
    args = parse_args()
    spark = SparkSession.builder.appName(f"analytics_app_{args.task}").getOrCreate()
    t_start = time.time()
    timings = {}
    out = args.output.rstrip("/")

    # ------------------------------------------------------------ load
    t = time.time()
    df = spark.read.parquet(args.input)
    if args.sample_fraction < 1.0:
        df = df.sample(False, args.sample_fraction, args.seed)

    label_col = args.label_col.strip()
    has_label = bool(label_col) and label_col in df.columns
    if label_col and not has_label and args.task in NEEDS_LABEL:
        fail(spark, f"Label column '{label_col}' was not found. Columns: {df.columns}")
    if args.task in NEEDS_LABEL and not has_label:
        fail(spark, f"Task '{args.task}' needs a label column (target).")
    if has_label:
        if label_col != "label":
            if "label" in df.columns:
                df = df.drop("label")
            df = df.withColumnRenamed(label_col, "label")
        df = df.withColumn("label", F.col("label").cast("double"))
        df = df.filter(F.col("label").isNotNull())

    if args.feature_cols.strip():
        feature_cols = [c.strip() for c in args.feature_cols.split(",") if c.strip()]
    else:
        feature_cols = [f.name for f in df.schema.fields
                        if f.name != "label" and f.dataType.typeName() in NUMERIC]
    if not feature_cols:
        fail(spark, "No numeric feature columns were found in this dataset.")
    if args.partitions > 0:
        df = df.repartition(args.partitions)

    if args.task == "class_stats":
        data = df.cache()
    else:
        cols = (["label"] if has_label else [])
        data = VectorAssembler(inputCols=feature_cols, outputCol="features",
                               handleInvalid="skip").transform(df) \
            .select(*cols, "features").cache()
    n_rows = data.count()
    timings["load_s"] = round(time.time() - t, 2)
    if n_rows == 0:
        fail(spark, "No rows left after removing missing values.")

    result = {"task": args.task, "rows": n_rows, "features": len(feature_cols),
              "feature_columns": feature_cols, "label_column": label_col if has_label else None,
              "partitions": data.rdd.getNumPartitions(), "executors": executor_count(spark),
              "spark_version": spark.version, "seed": args.seed}

    # ------------------------------------------------------------ tasks
    if args.task in ("rf", "naive_bayes"):
        data, classes = index_labels(spark, data)
        n_classes = len(classes)
        train, test = data.randomSplit([0.8, 0.2], seed=args.seed)
        result["classes"] = n_classes

        if args.task == "rf":
            est = RandomForestClassifier(labelCol="label", featuresCol="features",
                                         numTrees=args.num_trees, maxDepth=args.max_depth,
                                         seed=args.seed)
            result["params"] = {"numTrees": args.num_trees, "maxDepth": args.max_depth}
        else:
            est = NaiveBayes(modelType=args.model_type, featuresCol="features",
                             labelCol="label")
            result["model_type"] = args.model_type

        t = time.time()
        model = est.fit(train)          # multinomial Naive Bayes raises here on negative values
        timings["fit_s"] = round(time.time() - t, 2)
        t = time.time()
        result.update(evaluate(model.transform(test), n_classes))
        timings["evaluate_s"] = round(time.time() - t, 2)
        if args.task == "rf":
            imp = sorted(zip(feature_cols, model.featureImportances.toArray().tolist()),
                         key=lambda x: -x[1])
            result["feature_importances"] = [{"feature": f, "importance": v} for f, v in imp]

    elif args.task == "kmeans":
        km = KMeans(k=args.k, maxIter=args.max_iter, seed=args.seed, featuresCol="features")
        t = time.time()
        model = km.fit(data)
        timings["fit_s"] = round(time.time() - t, 2)
        t = time.time()
        pred = model.transform(data)
        sizes = {int(r["prediction"]): int(r["count"])
                 for r in pred.groupBy("prediction").count().collect()}
        result.update({"params": {"k": args.k, "maxIter": args.max_iter},
                       "cluster_sizes": sizes, "training_cost": model.summary.trainingCost,
                       "iterations": model.summary.numIter,
                       "centers": [c.tolist() for c in model.clusterCenters()]})
        if has_label:
            ct = pred.groupBy("prediction", "label").count().collect()
            result["label_purity"] = sum(
                max(int(r["count"]) for r in ct if r["prediction"] == c)
                for c in {r["prediction"] for r in ct}) / n_rows
        if not args.no_silhouette and args.k > 1:
            result["silhouette"] = ClusteringEvaluator().evaluate(pred)
        timings["evaluate_s"] = round(time.time() - t, 2)

    elif args.task == "correlation":
        all_cols = (["label"] if has_label else []) + feature_cols
        vec = VectorAssembler(inputCols=all_cols, outputCol="all", handleInvalid="skip") \
            .transform(df).select("all")
        t = time.time()
        matrix = Correlation.corr(vec, "all", "pearson").head()[0].toArray()
        timings["fit_s"] = round(time.time() - t, 2)
        first = 1 if has_label else 0
        if has_label:
            result["correlation_with_label"] = sorted(
                [{"feature": all_cols[j], "corr_with_label": float(matrix[0][j])}
                 for j in range(1, len(all_cols))], key=lambda d: -abs(d["corr_with_label"]))
        result["top_correlated_pairs"] = sorted(
            [{"a": all_cols[i], "b": all_cols[j], "corr": float(matrix[i][j])}
             for i in range(first, len(all_cols)) for j in range(i + 1, len(all_cols))],
            key=lambda d: -abs(d["corr"]))[:15]
        if len(all_cols) <= 40:
            result["matrix_columns"] = all_cols
            result["matrix"] = [[float(v) for v in row] for row in matrix]

    elif args.task == "class_stats":
        aggs = [F.count("*").alias("rows")]
        for c in feature_cols:
            aggs += [F.mean(c).alias(f"{c}__mean"), F.stddev(c).alias(f"{c}__std")]
        t = time.time()
        rows = data.groupBy("label").agg(*aggs).orderBy("label").collect()
        timings["fit_s"] = round(time.time() - t, 2)
        result["per_class"] = [r.asDict() for r in rows]

    # ------------------------------------------------------------ output
    timings["total_s"] = round(time.time() - t_start, 2)
    result["timings"] = timings
    write_json(spark, result, out + "/result")
    print("task:", args.task, "| rows:", n_rows, "| timings:", timings)
    spark.stop()


if __name__ == "__main__":
    main()
