
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.dummy import DummyRegressor

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "train_FD001_with_RUL.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load processed data
data = pd.read_csv(DATA_PATH)

# Remove constant sensors
constant_sensors = [
    "sensor_1", "sensor_5", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19"
]

# Features must not contain engine ID, last cycle or target RUL
excluded_columns = [
    "engine_id", "last_cycle", "RUL"
]

excluded_columns += constant_sensors

feature_columns = [
    col for col in data.columns
    if col not in excluded_columns
]

X = data[feature_columns]
y = data["RUL"]
groups = data["engine_id"]

print("Number of features:", len(feature_columns))
print("Features:", feature_columns)

# Split by complete engine IDs
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, val_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_val = X.iloc[val_indices]

y_train = y.iloc[train_indices]
y_val = y.iloc[val_indices]

train_engines = set(groups.iloc[train_indices])
val_engines = set(groups.iloc[val_indices])

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Training engines:", len(train_engines))
print("Validation engines:", len(val_engines))
print("Engine overlap:", len(train_engines.intersection(val_engines)))

# Baseline model: predicts the training median RUL
baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

# Main model: CPU-friendly gradient boosting
model = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=15,
    learning_rate=0.08,
    l2_regularization=1.0,
    random_state=42
)

print("\nTraining HistGradientBoosting model...")
model.fit(X_train, y_train)

predictions = model.predict(X_val)

# Evaluation
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print(f"\n{name}")
    print(f"MAE:  {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")

    return {"model": name, "MAE": mae, "RMSE": rmse}

baseline_results = evaluate_model(
    "Median baseline", y_val, baseline_predictions
)

model_results = evaluate_model(
    "HistGradientBoosting", y_val, predictions
)

# Save model and feature information
joblib.dump(
    {
        "model": model,
        "features": feature_columns
    },
    MODEL_DIR / "rul_model.joblib"
)

# Save evaluation results
results = pd.DataFrame([baseline_results, model_results])
results.to_csv(REPORT_DIR / "model_evaluation.csv", index=False)

print("\nModel saved successfully!")
print("Evaluation results saved successfully!")
print("\nTraining completed!")
