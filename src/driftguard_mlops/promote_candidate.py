import os
import json

import mlflow
import pandas as pd

from pathlib import Path

from mlflow import MlflowClient
from sklearn.metrics import average_precision_score

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"
MODEL_NAME = "driftguard-machine-failure"
MODEL_ALIAS = "champion"
TARGET = "machine_failure"
MIN_IMPROVEMENT = float(os.getenv("MIN_AP_IMPROVEMENT", "0.001"))


mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
client = MlflowClient()


# Load the newly registered candidate version.

candidate_version = (REPORT_DIR / "latest_model_version.txt").read_text().strip()


# Load test dataset.

test_df = pd.read_csv(DATA_DIR / "test.csv")
X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]


# Load candidate and existing champion.

candidate = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{candidate_version}")
champion_info = client.get_model_version_by_alias(name=MODEL_NAME, alias=MODEL_ALIAS)
champion_version = str(champion_info.version)
champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

# Evaluate both models on the same holdout data.

candidate_predictions = candidate.predict(X_test)
champion_predictions = champion.predict(X_test)

candidate_ap = average_precision_score(
    y_test,
    candidate_predictions["failure_probability"],
)
champion_ap = average_precision_score(
    y_test,
    champion_predictions["failure_probability"],
)

results = {
    "candidate_version": candidate_version,
    "champion_version": champion_version,
    "candidate_pr_auc": float(candidate_ap),
    "champion_pr_auc": float(champion_ap),
    "improvement": float(candidate_ap - champion_ap),
}


print(json.dumps(results, indent=4))


REPORT_DIR.mkdir(exist_ok=True)

with open(REPORT_DIR / "model_comparison.json", "w") as file:
    json.dump(results, file, indent=4)


# Promotion decision.

if candidate_ap >= champion_ap + MIN_IMPROVEMENT:

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=candidate_version,
    )

    print("\nCandidate promoted to CHAMPION.")

else:

    print("\nCandidate failed evaluation.")
    print("Existing champion retained.")
