
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "reports"

data = pd.read_csv(
    REPORT_DIR / "official_test_predictions.csv"
)

data["absolute_error"] = data["prediction_error"].abs()

print("\n========== ERROR ANALYSIS ==========")

print("\nAverage absolute error:")
print(f"{data['absolute_error'].mean():.2f} cycles")

print("\nLargest prediction errors:")
print(
    data.nlargest(10, "absolute_error")[
        ["engine_id", "actual_RUL", "predicted_RUL",
         "prediction_error"]
    ].to_string(index=False)
)

print("\nError distribution:")
print(f"Within 10 cycles: {(data['absolute_error'] <= 10).sum()}")
print(f"Within 20 cycles: {(data['absolute_error'] <= 20).sum()}")
print(f"Within 30 cycles: {(data['absolute_error'] <= 30).sum()}")

# Actual vs predicted RUL
plt.figure(figsize=(8, 6))
plt.scatter(data["actual_RUL"], data["predicted_RUL"], alpha=0.7)

minimum = min(data["actual_RUL"].min(), data["predicted_RUL"].min())
maximum = max(data["actual_RUL"].max(), data["predicted_RUL"].max())

plt.plot([minimum, maximum], [minimum, maximum], "r--")
plt.xlabel("Actual RUL (cycles)")
plt.ylabel("Predicted RUL (cycles)")
plt.title("Actual vs Predicted RUL")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=150
)
plt.close()

# Prediction error distribution
plt.figure(figsize=(8, 5))
plt.hist(data["prediction_error"], bins=15, edgecolor="black")
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Prediction Error (cycles)")
plt.ylabel("Number of Engines")
plt.title("RUL Prediction Error Distribution")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "prediction_error_distribution.png",
    dpi=150
)
plt.close()

print("\nDiagnostic graphs saved successfully!")
