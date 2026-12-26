
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "CMAPSSData"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Define dataset columns
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load training data
train = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Create RUL target
last_cycles = train.groupby("engine_id")["cycle"].max()

train["last_cycle"] = train["engine_id"].map(last_cycles)
train["RUL"] = train["last_cycle"] - train["cycle"]

print("\n========== RUL INFORMATION ==========")
print(train[["engine_id", "cycle", "last_cycle", "RUL"]].head(10))

print("\n========== RUL STATISTICS ==========")
print(train["RUL"].describe().round(2))

# Detect constant sensors
sensor_columns = [f"sensor_{i}" for i in range(1, 22)]

constant_sensors = [
    col for col in sensor_columns
    if train[col].nunique() <= 1
]

print("\n========== CONSTANT SENSORS ==========")
print(constant_sensors)

print("\nNumber of constant sensors:", len(constant_sensors))

# Plot sensor trends for one engine
engine_data = train[train["engine_id"] == 1]

plot_sensors = [
    col for col in sensor_columns
    if col not in constant_sensors
][:3]

fig, axes = plt.subplots(3, 1, figsize=(10, 9))

for ax, sensor in zip(axes, plot_sensors):
    ax.plot(engine_data["cycle"], engine_data[sensor])
    ax.set_title(f"{sensor} over operating cycles")
    ax.set_xlabel("Operating cycle")
    ax.set_ylabel("Sensor reading")
    ax.grid(True)

plt.tight_layout()

plot_path = REPORTS_DIR / "engine_1_sensor_trends.png"
plt.savefig(plot_path, dpi=150)
plt.close()

# Save processed training data
output_path = PROCESSED_DIR / "train_FD001_with_RUL.csv"
train.to_csv(output_path, index=False)

print("\n========== OUTPUT ==========")
print("Processed dataset saved to:", output_path)
print("Sensor plot saved to:", plot_path)
print("\nFeature engineering completed!")
