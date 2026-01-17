# Fraud Detection with Apache Spark

This folder contains the runnable Spark code, outputs, report, and presentation for the fraud detection project.

## Requirements
- Apache Spark (tested with Spark 4.x)
- Python 3.9+
- `pyspark` available in the Spark distribution
- Optional (for plots): `matplotlib`

Install matplotlib (optional, for ROC plots):
```
python -m pip install matplotlib
```

## Project Files
- `fraud_detection_spark.py` – main Spark ML pipeline (runs end‑to‑end).
- `Final Transactions.csv` – input dataset.
- `outputs/metrics/` – JSON metrics per model.
- `outputs/plots/` – ROC curves per model.
- `outputs/feature_importance/` – per‑model feature importance CSVs.
- `report.md` – project report.
- `presentation.md` – 9‑slide presentation outline.

## How to Run
From the root project directory:
```
spark-submit BigDataAnalytics_Projects/fraud_detection_spark.py --input-csv "BigDataAnalytics_Projects/Final Transactions.csv" --sample-fraction 0.1
```

If you want to run on the full dataset, omit `--sample-fraction`:
```
spark-submit BigDataAnalytics_Projects/fraud_detection_spark.py --input-csv "BigDataAnalytics_Projects/Final Transactions.csv"
```

If ROC plotting is slow or fails, reduce the plot sample:
```
spark-submit BigDataAnalytics_Projects/fraud_detection_spark.py --input-csv "BigDataAnalytics_Projects/Final Transactions.csv" --plot-sample 0.002
```

## Outputs
After running, you should see:
- `outputs/metrics/LogisticRegression_metrics.json`
- `outputs/metrics/RandomForest_metrics.json`
- `outputs/metrics/GBT_metrics.json`
- `outputs/plots/*_roc.png`
- `outputs/feature_importance/<Model>/feature_importance.csv`

