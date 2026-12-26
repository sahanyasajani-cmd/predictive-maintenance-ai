
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train_FD001_with_RUL.csv"
TEST_DIR = PROJECT_DIR / "data" / "raw" / "CMAPSSData"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

data = pd.read_csv(TRAIN_PATH)

constant_sensors = [
    "sensor_1", "sensor_5", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19"
]

excluded = ["engine_id", "last_cycle", "RUL"] + constant_sensors

features = [c for c in data.columns if c not in excluded]

X = data[features]
y = data["RUL"].clip(upper=125)
groups = data["engine_id"]

# Engine-level validation split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(X, y, groups=groups)
)

model = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=15,
    learning_rate=0.08,
    l2_regularization=1.0,
    random_state=42
)

print("Training capped RUL model...")
model.fit(X.iloc[train_idx], y.iloc[train_idx])

val_predictions = model.predict(X.iloc[val_idx])

val_mae = mean_absolute_error(y.iloc[val_idx], val_predictions)
val_rmse = np.sqrt(
    mean_squared_error(y.iloc[val_idx], val_predictions)
)

# Load official test dataset
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test = pd.read_csv(
    TEST_DIR / "test_FD001.txt",
    sep=r"\s+",
    header=None
)

test = test.iloc[:, :26]
test.columns = columns

actual_rul = pd.read_csv(
    TEST_DIR / "RUL_FD001.txt",
    sep=r"\s+",
    header=None
).iloc[:, 0]

latest = (
    test.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
    .reset_index(drop=True)
)

test_predictions = model.predict(latest[features])

# Evaluate on both original and capped actual RUL
capped_actual = actual_rul.clip(upper=125)

test_mae_raw = mean_absolute_error(actual_rul, test_predictions)
test_rmse_raw = np.sqrt(
    mean_squared_error(actual_rul, test_predictions)
)

test_mae_capped = mean_absolute_error(capped_actual, test_predictions)
test_rmse_capped = np.sqrt(
    mean_squared_error(capped_actual, test_predictions)
)

print("\n========== CAPPED MODEL RESULTS ==========")
print(f"Validation MAE: {val_mae:.2f}")
print(f"Validation RMSE: {val_rmse:.2f}")

print("\nOfficial test against original RUL:")
print(f"MAE: {test_mae_raw:.2f}")
print(f"RMSE: {test_rmse_raw:.2f}")

print("\nOfficial test against RUL capped at 125:")
print(f"MAE: {test_mae_capped:.2f}")
print(f"RMSE: {test_rmse_capped:.2f}")

# Save separately; do not overwrite original model
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

joblib.dump(
    {"model": model, "features": features},
    MODEL_DIR / "rul_model_capped_125.joblib"
)

print("\nCapped model saved successfully!")

comparison = pd.DataFrame({
    "engine_id": latest["engine_id"],
    "actual_RUL": actual_rul,
    "predicted_RUL_capped_model": test_predictions.round(2)
})

comparison.to_csv(
    REPORT_DIR / "capped_model_predictions.csv",
    index=False
)

print("Prediction results saved successfully!")
