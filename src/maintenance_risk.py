
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "CMAPSSData" / "test_FD001.txt"
ANOMALY_PATH = ROOT / "reports" / "test_engine_anomaly_summary.csv"
MODEL_PATH = ROOT / "models" / "rul_model_capped_125.joblib"

OUTPUT_PATH = ROOT / "reports" / "maintenance_risk_results.csv"

# Dataset columns
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load test data
df = pd.read_csv(
    DATA_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)

# Get the latest record for each engine
latest = (
    df.sort_values("cycle")
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
    .reset_index(drop=True)
)

# Load RUL model
saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
features = saved_model["features"]

# Predict RUL
latest["predicted_RUL"] = model.predict(
    latest[features]
)

latest["predicted_RUL"] = (
    latest["predicted_RUL"].clip(lower=0)
)

# Load actual test-engine anomaly results
anomalies = pd.read_csv(ANOMALY_PATH)

latest = latest.merge(
    anomalies[
        [
            "engine_id",
            "total_records",
            "anomalous_records",
            "anomaly_percentage"
        ]
    ],
    on="engine_id",
    how="left"
)

# Check for missing anomaly results
if latest["anomaly_percentage"].isna().any():
    raise ValueError("Some engines are missing anomaly results.")

# Risk classification
def classify_risk(row):

    rul = row["predicted_RUL"]
    anomaly_rate = row["anomaly_percentage"]

    if rul <= 15 or anomaly_rate >= 10:
        return "Critical"

    elif rul <= 30 or anomaly_rate >= 7:
        return "High"

    elif rul <= 60 or anomaly_rate >= 5:
        return "Medium"

    else:
        return "Low"


latest["maintenance_risk"] = latest.apply(
    classify_risk,
    axis=1
)

# Maintenance recommendations
recommendations = {
    "Critical": "Immediate inspection recommended",
    "High": "Schedule maintenance soon",
    "Medium": "Increase monitoring frequency",
    "Low": "Continue routine monitoring"
}

latest["maintenance_recommendation"] = (
    latest["maintenance_risk"].map(recommendations)
)

# Explain why each engine received its risk level
def explain_risk(row):

    reasons = []

    rul = row["predicted_RUL"]
    anomaly_rate = row["anomaly_percentage"]

    if rul <= 15:
        reasons.append("Very low predicted RUL (15 cycles or less)")

    elif rul <= 30:
        reasons.append("Low predicted RUL (30 cycles or less)")

    elif rul <= 60:
        reasons.append("Moderately low predicted RUL (60 cycles or less)")

    if anomaly_rate >= 10:
        reasons.append("High sensor anomaly rate (10% or more)")

    elif anomaly_rate >= 7:
        reasons.append("Elevated sensor anomaly rate (7% or more)")

    elif anomaly_rate >= 5:
        reasons.append("Moderate sensor anomaly rate (5% or more)")

    if not reasons:
        reasons.append("No elevated risk indicators under current rules")

    return "; ".join(reasons)


latest["risk_explanation"] = latest.apply(
    explain_risk,
    axis=1
)


# Save results
latest.to_csv(OUTPUT_PATH, index=False)

# Display results
print("\nUPDATED MAINTENANCE RISK CLASSIFICATION")
print("=" * 55)

print("\nRisk distribution:")
print(latest["maintenance_risk"].value_counts())

print("\nEngine maintenance results:")
print(
    latest[
       [
    "engine_id",
    "predicted_RUL",
    "anomaly_percentage",
    "maintenance_risk",
    "risk_explanation",
    "maintenance_recommendation"
]
    ].head(20).round(2).to_string(index=False)
)

print("\nHighest-risk engines:")
print(
    latest.sort_values(
        ["maintenance_risk", "predicted_RUL"],
        ascending=[True, True]
    )[
        [
            "engine_id",
            "predicted_RUL",
            "anomaly_percentage",
            "maintenance_risk"
        ]
    ].head(15).round(2).to_string(index=False)
)

print("\nUpdated maintenance results saved successfully!")
print(OUTPUT_PATH)
