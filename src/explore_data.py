
import pandas as pd
from pathlib import Path

# Locate the dataset
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "CMAPSSData"

# NASA FD001 has 26 columns:
# 2 identifiers + 3 operating settings + 21 sensors
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load training and testing data
train = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

test = pd.read_csv(
    DATA_DIR / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

rul = pd.read_csv(
    DATA_DIR / "RUL_FD001.txt",
    sep=r"\s+",
    header=None,
    names=["actual_RUL"]
)

# Explore the dataset
print("\n========== DATASET OVERVIEW ==========")

print("\nTraining data shape:", train.shape)
print("Testing data shape:", test.shape)
print("Actual RUL shape:", rul.shape)

print("\n========== FIRST 5 TRAINING RECORDS ==========")
print(train.head())

print("\n========== DATASET INFORMATION ==========")
print(train.info())

print("\n========== ENGINE INFORMATION ==========")
print("Number of training engines:", train["engine_id"].nunique())
print("Number of testing engines:", test["engine_id"].nunique())

print("\n========== CYCLE INFORMATION ==========")
print("Minimum cycle:", train["cycle"].min())
print("Maximum cycle:", train["cycle"].max())

print("\n========== SENSOR STATISTICS ==========")
print(train.iloc[:, 5:].describe().round(2))

print("\n========== MISSING VALUES ==========")
print(train.isnull().sum().sum())

print("\nDataset exploration completed successfully!")
