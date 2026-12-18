# analytics.py
# Spark analytics / machine-learning tasks for the HIGGS dataset (also works on any
# Parquet dataset with a numeric 0/1 "label" column and numeric feature columns).
#
# Tasks (--task):
#   rf           supervised   Random Forest classification (AUC, accuracy, feature importances)
#   kmeans       unsupervised K-Means clustering (cluster sizes, centres, silhouette, label purity)
#   correlation  feature analysis: Pearson correlation matrix + correlation with the label
#   class_stats  aggregation: mean / stddev of every feature per class (group-by)
#   naive_bayes  supervised   Naive Bayes. With --model-type multinomial (default) it is EXPECTED
#                to FAIL on HIGGS because the features contain negative values.
#                Re-run with --model-type gaussian for the working alternative.
#   bench        benchmark: loads the data once, then runs Random Forest and K-Means fits
#                --repeats times each and records every fit time (for speedup/efficiency tables).
#
# Example (spark-submit on EMR):
#   spark-submit analytics.py --task rf \
#       --input s3://BUCKET/parquet/ --output s3://BUCKET/results/rf/ \
#       --partitions 64 --num-trees 100 --max-depth 10
#
# Time-based aggregation is not applicable: HIGGS has no time column.

import argparse
import json
import statistics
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


def parse_args():
    p = argparse.ArgumentParser(description="Spark analytics tasks")
    p.add_argument("--task", required=True,
                   choices=["rf", "kmeans", "correlation", "class_stats", "naive_bayes", "bench"])
    p.add_argument("--input", required=True, help="Parquet path (local or s3://)")
    p.add_argument("--output", required=True, help="output folder (local or s3://)")
    p.add_argument("--partitions", type=int, default=0,
                   help="repartition the input to this many partitions (0 = keep as is)")
    p.add_argument("--sample-fraction", type=float, default=1.0,
                   help="use only a fraction of the rows (for quick tests)")
    p.add_argument("--seed", type=int, default=42)
    # random forest
    p.add_argument("--num-trees", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=10)
    # k-means
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--no-silhouette", action="store_true")
    # benchmark
    p.add_argument("--repeats", type=int, default=3,
                   help="bench task: number of timed repetitions of each algorithm")
    # naive bayes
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


def main():
    args = parse_args()
    spark = SparkSession.builder.appName(f"analytics_{args.task}").getOrCreate()
    t_start = time.time()
    timings = {}
    out = args.output.rstrip("/")

    # ------------------------------------------------------------ load + prepare
    t = time.time()
    df = spark.read.parquet(args.input)
    if args.sample_fraction < 1.0:
        df = df.sample(False, args.sample_fraction, args.seed)
    if args.partitions > 0:
        df = df.repartition(args.partitions)
    df = df.withColumn("label", F.col("label").cast("double"))
    feature_cols = [c for c in df.columns if c != "label"]

    # class_stats works directly on the DataFrame; the others need a feature vector.
    if args.task == "class_stats":
        data = df.cache()
    else:
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        data = assembler.transform(df).select("label", "features").cache()
    n_rows = data.count()                       # forces the read + cache
    timings["load_s"] = round(time.time() - t, 2)

    result = {"task": args.task, "rows": n_rows, "features": len(feature_cols),
              "partitions": data.rdd.getNumPartitions(),
              "executors": executor_count(spark),
              "default_parallelism": spark.sparkContext.defaultParallelism,
              "spark_version": spark.version, "seed": args.seed}

    # ------------------------------------------------------------ tasks
    if args.task == "rf":
        train, test = data.randomSplit([0.8, 0.2], seed=args.seed)
        rf = RandomForestClassifier(labelCol="label", featuresCol="features",
                                    numTrees=args.num_trees, maxDepth=args.max_depth,
                                    seed=args.seed)
        t = time.time()
        model = rf.fit(train)
        timings["fit_s"] = round(time.time() - t, 2)

        t = time.time()
        pred = model.transform(test)
        auc = BinaryClassificationEvaluator(labelCol="label",
                                            metricName="areaUnderROC").evaluate(pred)
        acc = MulticlassClassificationEvaluator(labelCol="label",
                                                metricName="accuracy").evaluate(pred)
        timings["evaluate_s"] = round(time.time() - t, 2)
        imp = sorted(zip(feature_cols, model.featureImportances.toArray().tolist()),
                     key=lambda x: -x[1])
        result.update({"params": {"numTrees": args.num_trees, "maxDepth": args.max_depth},
                       "auc": auc, "accuracy": acc,
                       "feature_importances": [{"feature": f, "importance": v} for f, v in imp]})

    elif args.task == "kmeans":
        km = KMeans(k=args.k, maxIter=args.max_iter, seed=args.seed, featuresCol="features")
        t = time.time()
        model = km.fit(data)
        timings["fit_s"] = round(time.time() - t, 2)

        t = time.time()
        pred = model.transform(data)
        sizes = {int(r["prediction"]): int(r["count"])
                 for r in pred.groupBy("prediction").count().collect()}
        # how well do the clusters line up with the true label?
        ct = pred.groupBy("prediction", "label").count().collect()
        purity = sum(max(int(r["count"]) for r in ct if r["prediction"] == c)
                     for c in {r["prediction"] for r in ct}) / n_rows
        result.update({"params": {"k": args.k, "maxIter": args.max_iter},
                       "cluster_sizes": sizes,
                       "training_cost": model.summary.trainingCost,
                       "iterations": model.summary.numIter,
                       "label_purity": purity,
                       "centers": [c.tolist() for c in model.clusterCenters()]})
        if not args.no_silhouette:
            result["silhouette"] = ClusteringEvaluator().evaluate(pred)
        timings["evaluate_s"] = round(time.time() - t, 2)

    elif args.task == "correlation":
        all_cols = ["label"] + feature_cols
        vec = VectorAssembler(inputCols=all_cols, outputCol="all").transform(df).select("all")
        t = time.time()
        matrix = Correlation.corr(vec, "all", "pearson").head()[0].toArray()
        timings["fit_s"] = round(time.time() - t, 2)
        with_label = sorted(
            [{"feature": all_cols[j], "corr_with_label": float(matrix[0][j])}
             for j in range(1, len(all_cols))],
            key=lambda d: -abs(d["corr_with_label"]))
        pairs = sorted(
            [{"a": all_cols[i], "b": all_cols[j], "corr": float(matrix[i][j])}
             for i in range(1, len(all_cols)) for j in range(i + 1, len(all_cols))],
            key=lambda d: -abs(d["corr"]))[:15]
        result.update({"correlation_with_label": with_label,
                       "top_correlated_pairs": pairs,
                       "matrix_columns": all_cols,
                       "matrix": [[float(v) for v in row] for row in matrix]})

    elif args.task == "class_stats":
        aggs = [F.count("*").alias("rows")]
        for c in feature_cols:
            aggs += [F.mean(c).alias(f"{c}__mean"), F.stddev(c).alias(f"{c}__std")]
        t = time.time()
        rows = data.groupBy("label").agg(*aggs).orderBy("label").collect()
        timings["fit_s"] = round(time.time() - t, 2)
        result["per_class"] = [r.asDict() for r in rows]

    elif args.task == "naive_bayes":
        train, test = data.randomSplit([0.8, 0.2], seed=args.seed)
        nb = NaiveBayes(modelType=args.model_type, featuresCol="features", labelCol="label")
        t = time.time()
        model = nb.fit(train)       # multinomial raises an exception on negative features
        timings["fit_s"] = round(time.time() - t, 2)
        pred = model.transform(test)
        auc = BinaryClassificationEvaluator(labelCol="label",
                                            metricName="areaUnderROC").evaluate(pred)
        acc = MulticlassClassificationEvaluator(labelCol="label",
                                                metricName="accuracy").evaluate(pred)
        result.update({"model_type": args.model_type, "auc": auc, "accuracy": acc})

    elif args.task == "bench":
        train, test = data.randomSplit([0.8, 0.2], seed=args.seed)
        train = train.cache()
        n_train = train.count()                 # materialise the cache before timing
        rf_times, km_times = [], []
        for _ in range(args.repeats):
            rf = RandomForestClassifier(labelCol="label", featuresCol="features",
                                        numTrees=args.num_trees, maxDepth=args.max_depth,
                                        seed=args.seed)
            t = time.time()
            rf_model = rf.fit(train)
            rf_times.append(round(time.time() - t, 2))

            km = KMeans(k=args.k, maxIter=args.max_iter, seed=args.seed,
                        featuresCol="features")
            t = time.time()
            km_model = km.fit(data)
            km_times.append(round(time.time() - t, 2))
        auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC") \
            .evaluate(rf_model.transform(test))
        result.update({
            "train_rows": n_train, "repeats": args.repeats,
            "params": {"numTrees": args.num_trees, "maxDepth": args.max_depth,
                       "k": args.k, "maxIter": args.max_iter},
            "rf_fit_times_s": rf_times,
            "rf_fit_median_s": statistics.median(rf_times),
            "rf_fit_mean_s": round(statistics.mean(rf_times), 2),
            "kmeans_fit_times_s": km_times,
            "kmeans_fit_median_s": statistics.median(km_times),
            "kmeans_fit_mean_s": round(statistics.mean(km_times), 2),
            "rf_auc": auc,
            "kmeans_iterations": km_model.summary.numIter,
            "kmeans_training_cost": km_model.summary.trainingCost})

    # ------------------------------------------------------------ output
    timings["total_s"] = round(time.time() - t_start, 2)
    result["timings"] = timings
    write_json(spark, result, out + "/result")

    print("task      :", args.task)
    print("rows      :", n_rows)
    print("executors :", result["executors"], "| partitions:", result["partitions"])
    for k in ("auc", "accuracy", "silhouette", "label_purity"):
        if k in result:
            print(f"{k:10}:", result[k])
    print("timings   :", timings)
    spark.stop()


if __name__ == "__main__":
    main()
