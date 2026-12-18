import json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

from driftguard_mlops.neural_network import FailureClassifier

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "machine_failure"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET].to_numpy()

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].to_numpy()


# --------------------------------------------------
# 3. Load preprocessor
# --------------------------------------------------

preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")

X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)


if hasattr(X_val_processed, "toarray"):
    X_val_processed = X_val_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()


X_val_processed = np.asarray(
    X_val_processed,
    dtype=np.float32,
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32,
)


# --------------------------------------------------
# 4. Load baseline model
# --------------------------------------------------

baseline_model = joblib.load(MODEL_DIR / "baseline_model.joblib")
baseline_val_prob = baseline_model.predict_proba(X_val_processed)[:, 1]
baseline_test_prob = baseline_model.predict_proba(X_test_processed)[:, 1]


# --------------------------------------------------
# 5. Load PyTorch model
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_DIR / "pytorch_model.pt",
    map_location=device,
    weights_only=True,
)

with open(MODEL_DIR / "pytorch_metadata.json", "r") as file:
    pytorch_metadata = json.load(file)

pytorch_model = FailureClassifier(input_features=checkpoint["input_features"]).to(
    device
)
pytorch_model.load_state_dict(checkpoint["model_state_dict"])

pytorch_model.eval()


X_val_tensor = torch.tensor(
    X_val_processed,
    dtype=torch.float32,
).to(device)
X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32,
).to(device)


with torch.no_grad():
    pytorch_val_prob = torch.sigmoid(pytorch_model(X_val_tensor)).cpu().numpy().ravel()
    pytorch_test_prob = (
        torch.sigmoid(pytorch_model(X_test_tensor)).cpu().numpy().ravel()
    )


# --------------------------------------------------
# 6. Select baseline threshold using validation
# --------------------------------------------------


def find_best_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1_scores = (
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = np.argmax(f1_scores)

    return float(thresholds[best_index])


baseline_threshold = find_best_threshold(y_val, baseline_val_prob)
pytorch_threshold = float(pytorch_metadata["decision_threshold"])


# --------------------------------------------------
# 7. Calculate test metrics
# --------------------------------------------------


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "decision_threshold": float(threshold),
    }


baseline_metrics = calculate_metrics(y_test, baseline_test_prob, baseline_threshold)
pytorch_metrics = calculate_metrics(y_test, pytorch_test_prob, pytorch_threshold)


# --------------------------------------------------
# 8. Generate evaluation report
# --------------------------------------------------

evaluation_results = {
    "baseline": baseline_metrics,
    "pytorch_model": pytorch_metrics,
    "decision_threshold": pytorch_threshold,
}

with open(REPORT_DIR / "evaluation.json", "w") as file:
    json.dump(evaluation_results, file, indent=4)


# --------------------------------------------------
# 9. Generate confusion matrices
# --------------------------------------------------

baseline_predictions = (baseline_test_prob >= baseline_threshold).astype(int)
pytorch_predictions = (pytorch_test_prob >= pytorch_threshold).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    baseline_predictions,
    labels=[0, 1],
    display_labels=["Normal", "Failure"],
    ax=axes[0],
)
axes[0].set_title("Logistic Regression")


ConfusionMatrixDisplay.from_predictions(
    y_test,
    pytorch_predictions,
    labels=[0, 1],
    display_labels=["Normal", "Failure"],
    ax=axes[1],
)

axes[1].set_title("PyTorch Neural Network")

plt.tight_layout()
plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=300,
)
plt.close()


# --------------------------------------------------
# 10. Generate Precision-Recall curve
# --------------------------------------------------

baseline_precision, baseline_recall, _ = precision_recall_curve(
    y_test, baseline_test_prob
)
pytorch_precision, pytorch_recall, _ = precision_recall_curve(y_test, pytorch_test_prob)


plt.figure(figsize=(8, 6))

plt.plot(
    baseline_recall,
    baseline_precision,
    label=f"Logistic Regression (AP={baseline_metrics['pr_auc']:.4f})",
)
plt.plot(
    pytorch_recall,
    pytorch_precision,
    label=f"PyTorch (AP={pytorch_metrics['pr_auc']:.4f})",
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    REPORT_DIR / "pr_curve.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 11. Print results
# --------------------------------------------------

print("\n========== FINAL EVALUATION ==========")

print("\nLogistic Regression:")
print(json.dumps(baseline_metrics, indent=4))

print("\nPyTorch Neural Network:")
print(json.dumps(pytorch_metrics, indent=4))

print("\nReports saved in:", REPORT_DIR)
