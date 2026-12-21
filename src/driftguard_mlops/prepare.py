import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"

SOURCE_DATA_PATH = Path(
    os.getenv(
        "DRIFTGUARD_DATA_PATH",
        str(DEFAULT_DATA_PATH),
    )
)
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]

df = pd.read_csv(
    SOURCE_DATA_PATH,
    usecols=COLS,
)

df = df.rename(
    columns={
        "Type": "type",
        "Air temperature [K]": "air_temp",
        "Process temperature [K]": "process_temp",
        "Rotational speed [rpm]": "rotational_speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "machine_failure",
    }
)

TARGET = "machine_failure"
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=RANDOM_STATE,
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=RANDOM_STATE,
)

train_df = pd.concat([X_train, y_train], axis=1)
val_df = pd.concat([X_val, y_val], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

numeric_features = [
    "air_temp",
    "process_temp",
    "rotational_speed",
    "torque",
    "tool_wear",
]

reference = {}

for feature in numeric_features:

    values = train_df[feature].to_numpy(dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))

    if len(edges) < 3:
        continue

    edges[0] = values.min() - 1_000_000
    edges[-1] = values.max() + 1_000_000

    counts, _ = np.histogram(
        values,
        bins=edges,
    )
    proportions = (counts + 1) / (counts.sum() + len(counts))

    reference[feature] = {"edges": edges.tolist(), "proportions": proportions.tolist()}

with open(REPORT_DIR / "reference_psi.json", "w") as file:
    json.dump(reference, file, indent=4)


print("Dataset splitting completed!")

print("\nDataset sizes:")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Testing:    {len(test_df)}")

print("\nFailure distribution:")

for name, dataset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:
    print(f"{'='*30}\n{name}:")
    print(dataset[TARGET].value_counts(normalize=True) * 100)
