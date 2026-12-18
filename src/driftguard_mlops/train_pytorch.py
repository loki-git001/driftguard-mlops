import json
import random

import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
)

from driftguard_mlops.neural_network import FailureClassifier

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "machine_failure"

RANDOM_STATE = 42
LEARNING_RATE = 0.001
BATCH_SIZE = 256
EPOCHS = 60
DROPOUT = 0.2


# --------------------------------------------------
# 2. Reproducibility
# --------------------------------------------------

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")


# --------------------------------------------------
# 3. Load datasets
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET].to_numpy()

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET].to_numpy()


# --------------------------------------------------
# 4. Load fitted preprocessor
# --------------------------------------------------

preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")

X_train_processed = preprocessor.transform(X_train)
X_val_processed = preprocessor.transform(X_val)


# Convert sparse matrices to dense arrays if necessary.

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_val_processed, "toarray"):
    X_val_processed = X_val_processed.toarray()


X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32,
)

X_val_processed = np.asarray(
    X_val_processed,
    dtype=np.float32,
)

input_features = X_train_processed.shape[1]

print(f"Input features: {input_features}")


# --------------------------------------------------
# 5. Convert data into PyTorch tensors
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
# 6. Calculate positive class weight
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
# 7. Initialize model, loss and optimizer
# --------------------------------------------------

model = FailureClassifier(input_features=input_features).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
)


# --------------------------------------------------
# 8. Training loop
# --------------------------------------------------

best_val_ap = -1
best_epoch = 0

training_history = []

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "pytorch_model.pt"

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(logits, y_batch)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

    train_loss = running_loss / len(train_dataset)

    # ----------------------------------------------
    # Validation
    # ----------------------------------------------

    model.eval()

    with torch.no_grad():

        val_logits = model(X_val_tensor.to(device))

        val_probabilities = torch.sigmoid(val_logits).cpu().numpy().ravel()

    val_ap = average_precision_score(
        y_val,
        val_probabilities,
    )

    training_history.append(
        {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "validation_pr_auc": float(val_ap),
        }
    )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {train_loss:.4f} "
        f"Validation PR-AUC: {val_ap:.4f}"
    )

    # ----------------------------------------------
    # Save best model
    # ----------------------------------------------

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


# --------------------------------------------------
# 9. Load best model
# --------------------------------------------------

checkpoint = torch.load(
    model_path,
    map_location=device,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()


# --------------------------------------------------
# 10. Select decision threshold using validation
# --------------------------------------------------

with torch.no_grad():

    val_logits = model(X_val_tensor.to(device))

    val_probabilities = torch.sigmoid(val_logits).cpu().numpy().ravel()


precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probabilities,
)

f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)

best_threshold_index = np.argmax(f1_scores)

best_threshold = float(thresholds[best_threshold_index])


# --------------------------------------------------
# 11. Save metadata and training history
# --------------------------------------------------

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
}

with open(
    MODEL_DIR / "pytorch_metadata.json",
    "w",
) as file:
    json.dump(metadata, file, indent=4)


with open(
    REPORT_DIR / "training_history.json",
    "w",
) as file:
    json.dump(training_history, file, indent=4)


print("\nTraining completed.")

print(f"Best epoch: {best_epoch}")
print(f"Best validation PR-AUC: {best_val_ap:.4f}")
print(f"Selected threshold: {best_threshold:.4f}")
