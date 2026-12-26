
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "reports"

original = pd.read_csv(
    REPORT_DIR / "official_test_predictions.csv"
)

capped = pd.read_csv(
    REPORT_DIR / "capped_model_predictions.csv"
)

# Calculate errors using original, uncapped actual RUL
original["error"] = (
    original["predicted_RUL"] - original["actual_RUL"]
)

capped["error"] = (
    capped["predicted_RUL_capped_model"] - capped["actual_RUL"]
)

original["absolute_error"] = original["error"].abs()
capped["absolute_error"] = capped["error"].abs()

def summarize(name, data):
    print(f"\n========== {name} ==========")

    print(f"MAE: {data['absolute_error'].mean():.2f}")
    print(
        f"RMSE: {np.sqrt((data['error'] ** 2).mean()):.2f}"
    )

    print(
        "Errors above 30 cycles:",
        (data["absolute_error"] > 30).sum()
    )

    print(
        "Overpredictions above 30 cycles:",
        (data["error"] > 30).sum()
    )

    print(
        "Underpredictions below -30 cycles:",
        (data["error"] < -30).sum()
    )

    print(
        "Largest absolute error:",
        f"{data['absolute_error'].max():.2f} cycles"
    )

summarize("ORIGINAL MODEL", original)
summarize("CAPPED MODEL", capped)

print("\n========== ENGINE COMPARISON ==========")

comparison = pd.DataFrame({
    "engine_id": original["engine_id"],
    "actual_RUL": original["actual_RUL"],
    "original_prediction": original["predicted_RUL"],
    "capped_prediction": capped["predicted_RUL_capped_model"]
})

comparison["original_error"] = (
    comparison["original_prediction"] - comparison["actual_RUL"]
)

comparison["capped_error"] = (
    comparison["capped_prediction"] - comparison["actual_RUL"]
)

print(
    comparison[
        comparison["engine_id"].isin([1, 15, 67])
    ].to_string(index=False)
)

print("\nComparison completed!")
