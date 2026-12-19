import json
import random
import subprocess
import yaml
import joblib
import numpy as np
import pandas as pd
import torch
import mlflow
import mlflow.pyfunc
import matplotlib.pyplot as plt

from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)

from mlflow.models import infer_signature
from mlflow import MlflowClient

from mlflow.exceptions import MlflowException

from driftguard_mlops.neural_network import FailureClassifier
from driftguard_mlops.inference import FailurePredictor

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
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

PARAMS_PATH = ROOT_DIR / os.getenv("PARAMS_FILE", "params.yaml")
DVC_FILE = ROOT_DIR / "data" / "ai4i2020.csv.dvc"

TARGET = "machine_failure"

EXPERIMENT_NAME = "DriftGuard-Machine-Failure"

REGISTERED_MODEL_NAME = "driftguard-machine-failure"

MODEL_ALIAS = "champion"


# --------------------------------------------------
# 2. Load configuration
# --------------------------------------------------

with open(PARAMS_PATH, "r") as file:

    params = yaml.safe_load(file)


config = params["pytorch"]

RANDOM_STATE = config["random_state"]

LEARNING_RATE = config["learning_rate"]

BATCH_SIZE = config["batch_size"]

EPOCHS = config["epochs"]

HIDDEN_DIMS = config["hidden_dims"]

DROPOUT = config["dropout"]

DATASET_VERSION = config["dataset_version"]

TRAIN_SPLIT = config["split"]["train"]

VALIDATION_SPLIT = config["split"]["validation"]

TEST_SPLIT = config["split"]["test"]


# --------------------------------------------------
# 3. Reproducibility
# --------------------------------------------------

random.seed(RANDOM_STATE)

np.random.seed(RANDOM_STATE)

torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(RANDOM_STATE)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")


# --------------------------------------------------
# 4. Dataset and Git information
# --------------------------------------------------

with open(DVC_FILE, "r") as file:

    dvc_metadata = yaml.safe_load(file)


DATASET_HASH = dvc_metadata["outs"][0]["md5"]


try:

    GIT_COMMIT = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        text=True,
    ).strip()

except subprocess.CalledProcessError:

    GIT_COMMIT = "unknown"


print(f"Dataset version: {DATASET_VERSION}")

print(f"DVC checksum: {DATASET_HASH}")

print(f"Git commit: {GIT_COMMIT}")


# --------------------------------------------------
# 5. MLflow configuration
# --------------------------------------------------

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(EXPERIMENT_NAME)

client = MlflowClient()


# --------------------------------------------------
# 6. Load datasets
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")

val_df = pd.read_csv(DATA_DIR / "validation.csv")

test_df = pd.read_csv(DATA_DIR / "test.csv")


X_train = train_df.drop(columns=[TARGET])

y_train = train_df[TARGET].to_numpy()


X_val = val_df.drop(columns=[TARGET])

y_val = val_df[TARGET].to_numpy()


X_test = test_df.drop(columns=[TARGET])

y_test = test_df[TARGET].to_numpy()


# --------------------------------------------------
# 7. Load fitted preprocessor
# --------------------------------------------------

preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")


X_train_processed = preprocessor.transform(X_train)

X_val_processed = preprocessor.transform(X_val)

X_test_processed = preprocessor.transform(X_test)


if hasattr(X_train_processed, "toarray"):

    X_train_processed = X_train_processed.toarray()


if hasattr(X_val_processed, "toarray"):

    X_val_processed = X_val_processed.toarray()


if hasattr(X_test_processed, "toarray"):

    X_test_processed = X_test_processed.toarray()


X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32,
)

X_val_processed = np.asarray(
    X_val_processed,
    dtype=np.float32,
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32,
)


input_features = X_train_processed.shape[1]


# --------------------------------------------------
# 8. Convert data into PyTorch tensors
# --------------------------------------------------

X_train_tensor = torch.tensor(X_train_processed)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32,
).unsqueeze(1)


X_val_tensor = torch.tensor(X_val_processed)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32,
).unsqueeze(1)


train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor,
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)


# --------------------------------------------------
# 9. Calculate positive class weight
# --------------------------------------------------

negative_count = np.sum(y_train == 0)

positive_count = np.sum(y_train == 1)

positive_class_weight = negative_count / positive_count


print(f"Negative samples: {negative_count}")

print(f"Positive samples: {positive_count}")

print(f"Positive class weight: {positive_class_weight:.4f}")


pos_weight = torch.tensor(
    [positive_class_weight],
    dtype=torch.float32,
    device=device,
)


# --------------------------------------------------
# 10. Initialize model, loss and optimizer
# --------------------------------------------------

model = FailureClassifier(
    input_features=input_features,
    hidden_dims=HIDDEN_DIMS,
    dropout=DROPOUT,
).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
)


# --------------------------------------------------
# 11. Evaluation functions
# --------------------------------------------------


def find_best_threshold(
    y_true,
    probabilities,
):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = np.argmax(f1_scores)

    return float(thresholds[best_index])


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "decision_threshold": float(threshold),
    }


# --------------------------------------------------
# 12. Start MLflow run
# --------------------------------------------------

with mlflow.start_run(
    run_name=os.getenv(
        "MLFLOW_RUN_NAME",
        f"pytorch-{DATASET_VERSION}",
    )
) as run:
    # ----------------------------------------------
    # Dataset and source tracking
    # ----------------------------------------------

    mlflow.set_tags(
        {
            "dataset.name": "AI4I-2020",
            "dataset.version": DATASET_VERSION,
            "dataset.dvc_md5": DATASET_HASH,
            "dataset.target": "Machine failure",
            "model.framework": "PyTorch",
            "model.type": "FailureClassifier",
            "git.commit": GIT_COMMIT,
            "model.config_version": os.getenv("MODEL_CONFIG_VERSION", "v1"),
            "workflow.type": os.getenv("WORKFLOW_TYPE", "manual"),
        }
    )

    # ----------------------------------------------
    # Model parameters
    # ----------------------------------------------

    mlflow.log_params(
        {
            "model.hidden_dims": str(HIDDEN_DIMS),
            "model.dropout": DROPOUT,
            "model.input_features": input_features,
            "training.epochs": EPOCHS,
            "training.batch_size": BATCH_SIZE,
            "training.learning_rate": LEARNING_RATE,
            "training.optimizer": "AdamW",
            "training.loss_function": "BCEWithLogitsLoss",
            "training.positive_class_weight": positive_class_weight,
            "training.random_state": RANDOM_STATE,
            "dataset.version": DATASET_VERSION,
            "splitting.train": TRAIN_SPLIT,
            "splitting.validation": VALIDATION_SPLIT,
            "splitting.test": TEST_SPLIT,
        }
    )

    # ----------------------------------------------
    # Training loop
    # ----------------------------------------------

    best_val_ap = -1

    best_epoch = 0

    training_history = []

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = MODEL_DIR / "pytorch_model.pt"

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch,
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)

        train_loss = running_loss / len(train_dataset)

        # ------------------------------------------
        # Validation
        # ------------------------------------------

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val_tensor.to(device))

            val_probabilities = torch.sigmoid(val_logits).cpu().numpy().ravel()

            validation_loss = criterion(
                val_logits,
                y_val_tensor.to(device),
            ).item()

        val_ap = average_precision_score(
            y_val,
            val_probabilities,
        )

        # ------------------------------------------
        # Epoch metrics
        # ------------------------------------------

        epoch_predictions = (val_probabilities >= 0.5).astype(int)

        val_precision = precision_score(
            y_val,
            epoch_predictions,
            zero_division=0,
        )

        val_recall = recall_score(
            y_val,
            epoch_predictions,
            zero_division=0,
        )

        val_f1 = f1_score(
            y_val,
            epoch_predictions,
            zero_division=0,
        )

        # ------------------------------------------
        # Log metrics to MLflow
        # ------------------------------------------

        mlflow.log_metrics(
            {
                "train_loss": float(train_loss),
                "validation_loss": float(validation_loss),
                "validation_precision": float(val_precision),
                "validation_recall": float(val_recall),
                "validation_f1": float(val_f1),
                "validation_pr_auc": float(val_ap),
            },
            step=epoch + 1,
        )

        training_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "validation_loss": float(validation_loss),
                "validation_pr_auc": float(val_ap),
            }
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {train_loss:.4f} "
            f"Validation Loss: {validation_loss:.4f} "
            f"Validation PR-AUC: {val_ap:.4f}"
        )

        # ------------------------------------------
        # Save best model
        # ------------------------------------------

        if val_ap > best_val_ap:

            best_val_ap = val_ap

            best_epoch = epoch + 1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_features": input_features,
                    "best_epoch": best_epoch,
                },
                model_path,
            )

    # ----------------------------------------------
    # Load best model
    # ----------------------------------------------

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    # ----------------------------------------------
    # Select classification threshold
    # ----------------------------------------------

    with torch.no_grad():

        val_logits = model(X_val_tensor.to(device))

        val_probabilities = torch.sigmoid(val_logits).cpu().numpy().ravel()

        test_logits = model(
            torch.tensor(
                X_test_processed,
                dtype=torch.float32,
            ).to(device)
        )

        test_probabilities = torch.sigmoid(test_logits).cpu().numpy().ravel()

    best_threshold = find_best_threshold(
        y_val,
        val_probabilities,
    )

    # ----------------------------------------------
    # Validation and test evaluation
    # ----------------------------------------------

    validation_metrics = calculate_metrics(
        y_val,
        val_probabilities,
        best_threshold,
    )

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold,
    )

    mlflow.log_param(
        "decision.threshold",
        best_threshold,
    )

    mlflow.log_metrics(
        {
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_f1": validation_metrics["f1"],
            "validation_pr_auc": validation_metrics["pr_auc"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_pr_auc": test_metrics["pr_auc"],
        }
    )

    # ----------------------------------------------
    # Save metadata
    # ----------------------------------------------

    metadata = {
        "input_features": input_features,
        "best_epoch": best_epoch,
        "best_validation_pr_auc": float(best_val_ap),
        "decision_threshold": best_threshold,
        "positive_class_weight": float(positive_class_weight),
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "random_state": RANDOM_STATE,
        "dataset_version": DATASET_VERSION,
        "dataset_dvc_md5": DATASET_HASH,
    }

    with open(
        MODEL_DIR / "pytorch_metadata.json",
        "w",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    with open(
        REPORT_DIR / "training_history.json",
        "w",
    ) as file:

        json.dump(
            training_history,
            file,
            indent=4,
        )

    evaluation_results = {
        "validation": validation_metrics,
        "test": test_metrics,
        "best_epoch": best_epoch,
        "best_validation_pr_auc": float(best_val_ap),
        "decision_threshold": best_threshold,
    }

    with open(
        REPORT_DIR / "evaluation.json",
        "w",
    ) as file:

        json.dump(
            evaluation_results,
            file,
            indent=4,
        )

    # ----------------------------------------------
    # Generate confusion matrix
    # ----------------------------------------------

    test_predictions = (test_probabilities >= best_threshold).astype(int)

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        labels=[0, 1],
        display_labels=["Normal", "Failure"],
        ax=ax,
    )

    ax.set_title("PyTorch Failure Classifier")

    plt.tight_layout()

    confusion_matrix_path = REPORT_DIR / "confusion_matrix.png"

    plt.savefig(
        confusion_matrix_path,
        dpi=300,
    )

    plt.close()

    # ----------------------------------------------
    # Generate precision-recall curve
    # ----------------------------------------------

    precision, recall, _ = precision_recall_curve(
        y_test,
        test_probabilities,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        label=f"PyTorch (AP={test_metrics['pr_auc']:.4f})",
    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    pr_curve_path = REPORT_DIR / "pr_curve.png"

    plt.savefig(
        pr_curve_path,
        dpi=300,
    )

    plt.close()

    # ----------------------------------------------
    # Log baseline metrics
    # ----------------------------------------------

    baseline_metrics_path = REPORT_DIR / "baseline_metrics.json"

    if baseline_metrics_path.exists():

        with open(
            baseline_metrics_path,
            "r",
        ) as file:

            baseline_metrics = json.load(file)

        mlflow.log_metrics(
            {
                "baseline.validation_average_precision": baseline_metrics[
                    "average_precision"
                ],
                "baseline.validation_failure_precision": baseline_metrics[
                    "classification_report"
                ]["1"]["precision"],
                "baseline.validation_failure_recall": baseline_metrics[
                    "classification_report"
                ]["1"]["recall"],
                "baseline.validation_failure_f1": baseline_metrics[
                    "classification_report"
                ]["1"]["f1-score"],
            }
        )

        mlflow.log_artifact(
            str(baseline_metrics_path),
            artifact_path="baseline",
        )

    # ----------------------------------------------
    # Log evaluation artifacts
    # ----------------------------------------------

    mlflow.log_artifact(
        str(confusion_matrix_path),
        artifact_path="evaluation",
    )

    mlflow.log_artifact(
        str(pr_curve_path),
        artifact_path="evaluation",
    )

    mlflow.log_artifact(
        str(REPORT_DIR / "evaluation.json"),
        artifact_path="evaluation",
    )

    mlflow.log_artifact(
        str(REPORT_DIR / "training_history.json"),
        artifact_path="training",
    )

    mlflow.log_artifact(
        str(MODEL_DIR / "pytorch_metadata.json"),
        artifact_path="configuration",
    )

    mlflow.log_artifact(
        str(PARAMS_PATH),
        artifact_path="configuration",
    )

    mlflow.log_artifact(
        str(model_path),
        artifact_path="model",
    )

    mlflow.log_artifact(
        str(MODEL_DIR / "preprocessor.joblib"),
        artifact_path="preprocessing",
    )

    # ----------------------------------------------
    # Package preprocessing and model together
    # ----------------------------------------------

    predictor = FailurePredictor(
        network=model,
        preprocessor=preprocessor,
        threshold=best_threshold,
    )

    input_example = X_val.iloc[:3].copy()

    output_example = predictor.predict(
        None,
        input_example,
    )

    model_signature = infer_signature(
        input_example,
        output_example,
    )

    # ----------------------------------------------
    # Log and register MLflow model
    # ----------------------------------------------

    model_info = mlflow.pyfunc.log_model(
        name="failure_predictor",
        python_model=predictor,
        code_paths=["src"],
        input_example=input_example,
        signature=model_signature,
        registered_model_name=REGISTERED_MODEL_NAME,
        pip_requirements=[
            "mlflow",
            "torch",
            "numpy",
            "pandas",
            "scikit-learn",
            "joblib",
        ],
    )
    model_version = str(model_info.registered_model_version)

    # ----------------------------------------------
    # Champion alias management
    # ----------------------------------------------

    latest_version_path = REPORT_DIR / "latest_model_version.txt"

    latest_version_path.write_text(
        model_version,
        encoding="utf-8",
    )

    mlflow.set_tags(
        {
            "registered_model.name": REGISTERED_MODEL_NAME,
            "registered_model.version": model_version,
            "model.best_epoch": best_epoch,
            "model.best_validation_pr_auc": float(best_val_ap),
        }
    )

    try:
        client.get_model_version_by_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS)

        print("\nChampion alias already exists.")
        print("New model registered as a candidate.")
        print(f"Candidate version: {model_version}")

    except MlflowException:
        print("\nNo existing champion alias found.")
        print("Model registered as candidate.")
        print(f"Candidate version: {model_version}")
        print("Promotion requires explicit evaluation.")

    # ----------------------------------------------
    # Final results
    # ----------------------------------------------

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation PR-AUC: {best_val_ap:.4f}")
    print(f"Decision threshold: {best_threshold:.4f}")
    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=4))
    print("\nMLflow Run ID:")
    print(run.info.run_id)
    print("\nRegistered model version:")
    print(model_version)
    print("\nMLflow model URI:")
    print(model_info.model_uri)
    print("\nChampion alias:")
    print(f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}")
