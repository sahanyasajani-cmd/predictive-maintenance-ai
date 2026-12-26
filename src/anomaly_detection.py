
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR / "data" / "raw" /
    "CMAPSSData" / "train_FD001.txt"
)

MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

data = pd.read_csv(
    DATA_PATH,
    sep=r"\s+",
    header=None
)

data = data.iloc[:, :26]
data.columns = columns

# Remove sensors that do not change
constant_sensors = [
    "sensor_1", "sensor_5", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19"
]

sensor_features = [
    col for col in columns
    if col.startswith("sensor_")
    and col not in constant_sensors
]

# Use sensor readings only
X = data[sensor_features]

print("Training records:", len(X))
print("Sensor features:", len(sensor_features))

# Scale sensor readings
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42,
    n_jobs=1
)

print("\nTraining Isolation Forest...")
model.fit(X_scaled)

# Predict anomalies
data["anomaly_prediction"] = model.predict(X_scaled)

data["anomaly_status"] = np.where(
    data["anomaly_prediction"] == -1,
    "Anomaly",
    "Normal"
)

data["anomaly_score"] = -model.decision_function(X_scaled)

# Save models and results
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": sensor_features
    },
    MODEL_DIR / "anomaly_model.joblib"
)

data.to_csv(
    REPORT_DIR / "anomaly_detection_results.csv",
    index=False
)

# Summary
anomaly_count = (data["anomaly_status"] == "Anomaly").sum()
normal_count = (data["anomaly_status"] == "Normal").sum()

print("\n========== ANOMALY DETECTION RESULTS ==========")
print("Total records:", len(data))
print("Normal records:", normal_count)
print("Anomalous records:", anomaly_count)
print(
    "Anomaly percentage:",
    f"{(anomaly_count / len(data)) * 100:.2f}%"
)

print("\nModel saved successfully!")
print("Anomaly results saved successfully!")
