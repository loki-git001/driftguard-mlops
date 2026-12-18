import joblib
import json
import yaml
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    average_precision_score,
    confusion_matrix,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
PARAMS_PATH = ROOT_DIR / "params.yaml"

TARGET = "machine_failure"

NUMERICAL_FEATURES = [
    "air_temp",
    "process_temp",
    "rotational_speed",
    "torque",
    "tool_wear",
]

CATEGORICAL_FEATURES = ["type"]

with open(PARAMS_PATH, "r") as file:
    params = yaml.safe_load(file)

baseline_params = params["baseline"]

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET]


scaler = StandardScaler()
one_hot_enc = OneHotEncoder(handle_unknown="ignore")
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", scaler, NUMERICAL_FEATURES),
        ("categorical", one_hot_enc, CATEGORICAL_FEATURES),
    ]
)


X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

model = LogisticRegression(
    class_weight=baseline_params["class_weight"],
    max_iter=baseline_params["max_iter"],
    random_state=baseline_params["random_state"],
)
model.fit(X_train_processed, y_train)

y_pred = model.predict(X_val_processed)
y_prob = model.predict_proba(X_val_processed)[:, 1]

report = classification_report(
    y_val,
    y_pred,
    output_dict=True,
)
avg_precision = average_precision_score(y_val, y_prob)
cm = confusion_matrix(y_val, y_pred, labels=[0, 1])

print("\nClassification Report:")
print(classification_report(y_val, y_pred))
print("Average Precision:", avg_precision)
print("\nConfusion Matrix:")
print(cm)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")
joblib.dump(model, MODEL_DIR / "baseline_model.joblib")

metrics = {
    "average_precision": float(avg_precision),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
}
with open(REPORT_DIR / "baseline_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)
