
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "CMAPSSData"
MODEL_PATH = PROJECT_DIR / "models" / "rul_model.joblib"
REPORT_DIR = PROJECT_DIR / "reports"

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load official test data and actual RUL values
test_data = pd.read_csv(
    DATA_DIR / "test_FD001.txt",
    sep=r"\s+",
    header=None
)

test_data = test_data.iloc[:, :26]
test_data.columns = columns

actual_rul = pd.read_csv(
    DATA_DIR / "RUL_FD001.txt",
    sep=r"\s+",
    header=None
).iloc[:, 0]

# Load trained model
saved = joblib.load(MODEL_PATH)
model = saved["model"]
features = saved["features"]

# Select the latest cycle for each test engine
latest_data = (
    test_data.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
    .reset_index(drop=True)
)

X_test = latest_data[features]

# Predict RUL
predictions = model.predict(X_test)

# Compare predictions with actual RUL
mae = mean_absolute_error(actual_rul, predictions)
rmse = np.sqrt(mean_squared_error(actual_rul, predictions))

print("\n========== OFFICIAL TEST RESULTS ==========")
print("Test engines:", len(latest_data))
print(f"MAE:  {mae:.2f} cycles")
print(f"RMSE: {rmse:.2f} cycles")

# Save individual predictions
results = pd.DataFrame({
    "engine_id": latest_data["engine_id"],
    "actual_RUL": actual_rul,
    "predicted_RUL": predictions.round(2),
})

results["prediction_error"] = (
    results["predicted_RUL"] - results["actual_RUL"]
).round(2)

REPORT_DIR.mkdir(exist_ok=True)

results.to_csv(
    REPORT_DIR / "official_test_predictions.csv",
    index=False
)

print("\nFirst 10 engine predictions:")
print(results.head(10).to_string(index=False))

print("\nResults saved successfully!")
