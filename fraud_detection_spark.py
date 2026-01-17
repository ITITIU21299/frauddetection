import argparse
import csv
import json
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array


def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fraud detection with Spark ML.")
    parser.add_argument(
        "--input-csv",
        default="Final Transactions.csv",
        help="Path to the transactions CSV file.",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Optional sampling fraction for faster experiments.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for sampling/splits."
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio.",
    )
    parser.add_argument(
        "--output-dir",
        default="BigDataAnalytics_Projects/outputs",
        help="Directory to store metrics and plots.",
    )
    parser.add_argument(
        "--plot-sample",
        type=float,
        default=0.05,
        help="Sampling fraction for ROC curve plotting.",
    )
    return parser.parse_args()


def add_time_features(df):
    df = df.withColumn(
        "TX_DATETIME",
        F.to_timestamp("TX_DATETIME", "yyyy-MM-dd HH:mm:ss"),
    )
    return (
        df.withColumn("TX_HOUR", F.hour("TX_DATETIME"))
        .withColumn("TX_DAY_OF_WEEK", F.dayofweek("TX_DATETIME"))
        .withColumn("TX_AMOUNT_LOG", F.log1p("TX_AMOUNT"))
    )


def evaluate_model(predictions, label_col: str = "TX_FRAUD") -> dict:
    metrics = {}
    evaluator_auc = BinaryClassificationEvaluator(
        labelCol=label_col, metricName="areaUnderROC"
    )
    metrics["auc"] = evaluator_auc.evaluate(predictions)

    evaluator_f1 = MulticlassClassificationEvaluator(
        labelCol=label_col, metricName="f1"
    )
    evaluator_acc = MulticlassClassificationEvaluator(
        labelCol=label_col, metricName="accuracy"
    )
    evaluator_precision = MulticlassClassificationEvaluator(
        labelCol=label_col, metricName="weightedPrecision"
    )
    evaluator_recall = MulticlassClassificationEvaluator(
        labelCol=label_col, metricName="weightedRecall"
    )
    metrics["f1"] = evaluator_f1.evaluate(predictions)
    metrics["accuracy"] = evaluator_acc.evaluate(predictions)
    metrics["precision"] = evaluator_precision.evaluate(predictions)
    metrics["recall"] = evaluator_recall.evaluate(predictions)
    return metrics


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_metrics(metrics: dict, output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def plot_roc(
    predictions,
    label_col: str,
    output_path: str,
    sample_fraction: float,
    seed: int,
    max_points: int = 200000,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    try:
        sampled = predictions.sample(
            withReplacement=False, fraction=sample_fraction, seed=seed
        )
        rows = (
            sampled.select(
                vector_to_array(F.col("probability"))[1].alias("score"),
                F.col(label_col).alias("label"),
            )
            .limit(max_points)
            .collect()
        )

        if not rows:
            return

        pairs = [(float(r["score"]), float(r["label"])) for r in rows]
        positives = sum(1 for _, label in pairs if label == 1.0)
        negatives = len(pairs) - positives
        if positives == 0 or negatives == 0:
            return

        pairs.sort(key=lambda x: x[0], reverse=True)

        tpr = [0.0]
        fpr = [0.0]
        tp = 0
        fp = 0
        prev_score = None

        for score, label in pairs:
            if prev_score is not None and score != prev_score:
                tpr.append(tp / positives)
                fpr.append(fp / negatives)
            if label == 1.0:
                tp += 1
            else:
                fp += 1
            prev_score = score

        tpr.append(tp / positives)
        fpr.append(fp / negatives)

        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label="ROC")
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()
    except Exception as exc:
        print(f"ROC plot skipped ({exc})")


def save_feature_importance(model_stage, feature_cols, output_path: str) -> None:
    if hasattr(model_stage, "featureImportances"):
        importances = model_stage.featureImportances.toArray().tolist()
    elif hasattr(model_stage, "coefficients"):
        importances = [abs(x) for x in model_stage.coefficients.toArray().tolist()]
    else:
        return

    ensure_dir(output_path)
    rows = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    csv_path = os.path.join(output_path, "feature_importance.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    spark = build_spark("FraudDetectionSpark")

    df = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(args.input_csv)
    )

    # Drop the unnamed index column if present.
    first_col = df.columns[0] if df.columns else None
    if first_col in ("", "_c0"):
        df = df.drop(first_col)

    # Basic cleanup and schema enforcement.
    df = df.dropna(subset=["TX_FRAUD"]).withColumn(
        "TX_FRAUD", F.col("TX_FRAUD").cast(T.IntegerType())
    )

    df = add_time_features(df).drop("TX_DATETIME")

    if args.sample_fraction < 1.0:
        df = df.sample(withReplacement=False, fraction=args.sample_fraction, seed=args.seed)

    df = df.cache()

    feature_cols = [
        "TX_AMOUNT",
        "TX_AMOUNT_LOG",
        "TX_TIME_SECONDS",
        "TX_TIME_DAYS",
        "CUSTOMER_ID",
        "TERMINAL_ID",
        "TX_HOUR",
        "TX_DAY_OF_WEEK",
    ]

    assembler = VectorAssembler(
        inputCols=feature_cols, outputCol="features_raw", handleInvalid="keep"
    )
    scaler = StandardScaler(
        inputCol="features_raw", outputCol="features", withStd=True, withMean=False
    )

    models = {
        "LogisticRegression": LogisticRegression(
            featuresCol="features", labelCol="TX_FRAUD", maxIter=50
        ),
        "RandomForest": RandomForestClassifier(
            featuresCol="features", labelCol="TX_FRAUD", numTrees=100, maxDepth=10
        ),
        "GBT": GBTClassifier(
            featuresCol="features", labelCol="TX_FRAUD", maxIter=50, maxDepth=5
        ),
    }

    train, test = df.randomSplit([args.train_ratio, 1 - args.train_ratio], seed=args.seed)

    ensure_dir(args.output_dir)
    plots_dir = os.path.join(args.output_dir, "plots")
    metrics_dir = os.path.join(args.output_dir, "metrics")
    importances_dir = os.path.join(args.output_dir, "feature_importance")
    ensure_dir(plots_dir)
    ensure_dir(metrics_dir)
    ensure_dir(importances_dir)

    for model_name, model in models.items():
        pipeline = Pipeline(stages=[assembler, scaler, model])
        fitted = pipeline.fit(train)
        preds = fitted.transform(test).cache()
        metrics = evaluate_model(preds, label_col="TX_FRAUD")
        print(f"\nModel: {model_name}")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

        save_metrics(
            metrics,
            os.path.join(metrics_dir, f"{model_name}_metrics.json"),
        )

        plot_roc(
            preds,
            label_col="TX_FRAUD",
            output_path=os.path.join(plots_dir, f"{model_name}_roc.png"),
            sample_fraction=args.plot_sample,
            seed=args.seed,
        )

        model_stage = fitted.stages[-1]
        save_feature_importance(
            model_stage,
            feature_cols,
            os.path.join(importances_dir, model_name),
        )

    spark.stop()


if __name__ == "__main__":
    main()



