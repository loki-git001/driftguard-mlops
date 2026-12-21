import numpy as np
import pandas as pd

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

SOURCE = ROOT_DIR / "data" / "ai4i2020.csv"

OUTPUT = ROOT_DIR / "data" / "ai4i2020_shifted.csv"


df = pd.read_csv(SOURCE)

rng = np.random.default_rng(42)


# Increased operating temperatures.

df["Air temperature [K]"] += 3.0

df["Process temperature [K]"] += 3.0


# Increased rotational speed.

df["Rotational speed [rpm]"] = (df["Rotational speed [rpm]"] * 1.08).round().astype(int)


# Increased torque.

df["Torque [Nm]"] *= 1.10


# Small additional sensor noise.

df["Torque [Nm]"] += rng.normal(
    0,
    1.5,
    len(df),
)


df.to_csv(OUTPUT, index=False)

print("Synthetic distribution shift created.")

print(f"Output: {OUTPUT}")

print("\nNew feature distributions:")

print(
    df[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
        ]
    ].describe()
)
