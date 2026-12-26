import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "reports" / "anomaly_detection_results.csv"
MODEL_PATH = ROOT / "models" / "anomaly_model.joblib"
REPORTS_DIR = ROOT / "reports"

# Load results and model information
df = pd.read_csv(RESULTS_PATH)
saved_data = joblib.load(MODEL_PATH)
sensor_features = saved_data["features"]

print("ANOMALY ANALYSIS")
print("=" * 50)

# 1. Compare sensor behaviour in anomalous and normal records
comparison = df.groupby("anomaly_status")[sensor_features].mean().T
comparison["mean_difference"] = (
    comparison["Anomaly"] - comparison["Normal"]
)

print("\nSensor comparison:")
print(comparison.round(3))

comparison.to_csv(REPORTS_DIR / "sensor_anomaly_comparison.csv")

# 2. Find engines with the most anomalous records
engine_summary = (
    df.groupby("engine_id")
    .agg(
        total_records=("anomaly_status", "size"),
        anomalous_records=(
            "anomaly_status",
            lambda x: (x == "Anomaly").sum()
        )
    )
)

engine_summary["anomaly_percentage"] = (
    engine_summary["anomalous_records"]
    / engine_summary["total_records"] * 100
)

engine_summary = engine_summary.sort_values(
    "anomalous_records", ascending=False
)

print("\nTop 10 engines with the most flagged records:")
print(engine_summary.head(10).round(2))

engine_summary.to_csv(
    REPORTS_DIR / "engine_anomaly_summary.csv"
)

# 3. Compare anomaly scores across cycles
cycle_summary = df.groupby("cycle").agg(
    average_anomaly_score=("anomaly_score", "mean"),
    anomalous_records=(
        "anomaly_status",
        lambda x: (x == "Anomaly").sum()
    )
)

cycle_summary.to_csv(
    REPORTS_DIR / "cycle_anomaly_summary.csv"
)

# 4. Create a graph of the most frequently flagged engines
top_engines = engine_summary.head(10).sort_values(
    "anomalous_records"
)

plt.figure(figsize=(10, 6))
plt.barh(
    top_engines.index.astype(str),
    top_engines["anomalous_records"]
)
plt.xlabel("Number of flagged records")
plt.ylabel("Engine ID")
plt.title("Top 10 Engines by Anomalous Records")
plt.tight_layout()
plt.savefig(
    REPORTS_DIR / "top_anomalous_engines.png",
    dpi=150
)
plt.close()

print("\nAnalysis completed successfully.")
print("Reports saved in the reports folder.")