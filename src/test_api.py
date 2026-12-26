
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "raw" / "CMAPSSData"
    / "test_FD001.txt"
)

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

df = pd.read_csv(
    DATA_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)

engine = (
    df[df["engine_id"] == 1]
    .sort_values("cycle")
    .tail(1)
)

features = [
    "cycle",
    "setting_1", "setting_2", "setting_3",
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]

payload = engine[features].iloc[0].to_dict()

import json

output_path = ROOT / "reports" / "api_test_input.json"

with open(output_path, "w") as file:
    json.dump(payload, file, indent=4)

print("Test input created successfully!")
print("Engine ID: 1")
print("Latest cycle:", int(engine["cycle"].iloc[0]))
print("Saved to:", output_path)
print("\nInput values:")
print(json.dumps(payload, indent=4))
