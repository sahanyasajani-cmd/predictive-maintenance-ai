
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "CMAPSSData" / "test_FD001.txt"
MODEL_PATH = ROOT / "models" / "anomaly_model.joblib"

OUTPUT_PATH = ROOT / "reports" / "test_anomaly_results.csv"

# Dataset columns
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load test dataset
df = pd.read_csv(
    DATA_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)

# Load saved anomaly detection model and scaler
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
scaler = saved_data["scaler"]
features = saved_data["features"]

# Apply the same scaler used during training
X = df[features]
X_scaled = scaler.transform(X)

# Predict anomalies
predictions = model.predict(X_scaled)

df["anomaly_prediction"] = predictions
df["anomaly_status"] = [
    "Anomaly" if value == -1 else "Normal"
    for value in predictions
]

df["anomaly_score"] = -model.decision_function(X_scaled)

# Calculate engine-level anomaly percentages
engine_summary = (
    df.groupby("engine_id")
    .agg(
        total_records=("anomaly_status", "size"),
        anomalous_records=(
            "anomaly_status",
            lambda x: (x == "Anomaly").sum()
        )
    )
    .reset_index()
)

engine_summary["anomaly_percentage"] = (
    engine_summary["anomalous_records"]
    / engine_summary["total_records"] * 100
)

# Save record-level results
df.to_csv(OUTPUT_PATH, index=False)

# Save engine-level summary
engine_summary.to_csv(
    ROOT / "reports" / "test_engine_anomaly_summary.csv",
    index=False
)

print("\nTEST DATA ANOMALY DETECTION")
print("=" * 50)

print("Total test records:", len(df))
print("Total test engines:", df["engine_id"].nunique())

print("\nOverall anomaly results:")
print(df["anomaly_status"].value_counts())

print("\nOverall anomaly percentage:")
print(
    round(
        (df["anomaly_status"] == "Anomaly").mean() * 100,
        2
    ),
    "%"
)

print("\nTop 10 test engines by anomaly percentage:")
print(
    engine_summary.sort_values(
        "anomaly_percentage",
        ascending=False
    ).head(10).round(2).to_string(index=False)
)

print("\nTest anomaly detection completed successfully!")
print("Results saved in reports folder.")
