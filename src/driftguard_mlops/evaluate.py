import json
import mlflow
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt

import os

from dotenv import load_dotenv


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------
# Load environment variables
load_dotenv()

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")

if not MLFLOW_TRACKING_URI:
    raise ValueError("MLFLOW_TRACKING_URI is not configured in .env")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports"

TARGET = "machine_failure"

REGISTERED_MODEL_NAME = "driftguard-machine-failure"

MODEL_ALIAS = "champion"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 2. MLflow configuration
# --------------------------------------------------

mlflow.set_tracking_uri("http://127.0.0.1:5000")


# --------------------------------------------------
# 3. Load test dataset
# --------------------------------------------------

test_df = pd.read_csv(DATA_DIR / "test.csv")

X_test = test_df.drop(columns=[TARGET])

y_test = test_df[TARGET]


# --------------------------------------------------
# 4. Load champion model
# --------------------------------------------------

model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}")


# --------------------------------------------------
# 5. Generate predictions
# --------------------------------------------------

predictions = model.predict(X_test)

probabilities = predictions["failure_probability"].to_numpy()

predicted_classes = predictions["prediction"].to_numpy()


# --------------------------------------------------
# 6. Calculate metrics
# --------------------------------------------------

report = classification_report(
    y_test,
    predicted_classes,
    output_dict=True,
    zero_division=0,
)

cm = confusion_matrix(
    y_test,
    predicted_classes,
    labels=[0, 1],
)

pr_auc = average_precision_score(
    y_test,
    probabilities,
)


evaluation_results = {
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "average_precision": float(pr_auc),
}


# --------------------------------------------------
# 7. Save evaluation report
# --------------------------------------------------

with open(
    REPORT_DIR / "champion_evaluation.json",
    "w",
) as file:

    json.dump(
        evaluation_results,
        file,
        indent=4,
    )


# --------------------------------------------------
# 8. Generate confusion matrix
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predicted_classes,
    labels=[0, 1],
    display_labels=["Normal", "Failure"],
    ax=ax,
)

ax.set_title("Champion Model Confusion Matrix")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "champion_confusion_matrix.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 9. Generate precision-recall curve
# --------------------------------------------------

precision, recall, _ = precision_recall_curve(
    y_test,
    probabilities,
)


plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"Champion (AP={pr_auc:.4f})",
)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title("Champion Precision-Recall Curve")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "champion_pr_curve.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 10. Print results
# --------------------------------------------------

print("\n========== CHAMPION EVALUATION ==========")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predicted_classes,
        zero_division=0,
    )
)

print("\nConfusion Matrix:")

print(cm)

print("\nAverage Precision:")

print(pr_auc)

print("\nReports saved in:")

print(REPORT_DIR)
