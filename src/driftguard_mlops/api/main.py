import os
import threading
import time
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
import numpy as np
from collections import deque
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "driftguard-machine-failure")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MODEL_REFRESH_SECONDS = int(os.getenv("MODEL_REFRESH_SECONDS", "60"))
if not MLFLOW_TRACKING_URI:
    raise RuntimeError("MLFLOW_TRACKING_URI environment variable is missing")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

client = MlflowClient()

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total prediction requests",
)

PREDICTION_ERRORS = Counter(
    "prediction_errors_total",
    "Total prediction errors",
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction API latency",
)

PREDICTION_PROBABILITY = Histogram(
    "model_prediction_probability",
    "Distribution of predicted failure probabilities",
    buckets=(
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ),
)

MODEL_VERSION_INFO = Gauge(
    "model_version_info",
    "Currently loaded model version",
    ["version"],
)

MODEL_LAST_TRAINING_TIMESTAMP = Gauge(
    "model_last_training_timestamp_seconds",
    "Registration timestamp of current champion",
)

RETRAINING_RUNS = Gauge(
    "retraining_runs_total",
    "Total MLflow retraining runs",
)

FEATURE_PSI = Gauge(
    "feature_population_stability_index",
    "Feature distribution PSI",
    ["feature"],
)

FEATURE_DRIFT_ALERT = Gauge(
    "feature_drift_alert",
    "Feature drift alert: 1 means threshold exceeded",
    ["feature"],
)


FEATURE_COLUMNS = [
    "type",
    "air_temp",
    "process_temp",
    "rotational_speed",
    "torque",
    "tool_wear",
]


def sensor_to_frame(sensor):

    return pd.DataFrame(
        [sensor.model_dump()],
        columns=FEATURE_COLUMNS,
    )


class MachineSensorInput(BaseModel):
    type: Literal["L", "M", "H"] = Field(
        ..., description="Machine product type: L, M, or H"
    )
    air_temp: float
    process_temp: float
    rotational_speed: int
    torque: float
    tool_wear: int


model = None
model_version = None
last_model_refresh = 0
model_lock = threading.Lock()


def refresh_retraining_metrics():

    try:
        experiment = client.get_experiment_by_name("DriftGuard-Machine-Failure")

        if experiment is None:
            return

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.workflow.type = 'retraining'",
            max_results=1000,
        )
        RETRAINING_RUNS.set(len(runs))

    except Exception as exc:
        print(f"Could not refresh retraining metrics: {exc}")


def load_champion_model(force=False):

    global model, model_version, last_model_refresh

    current_time = time.time()
    if (
        not force
        and model is not None
        and current_time - last_model_refresh < MODEL_REFRESH_SECONDS
    ):
        return

    with model_lock:
        current_time = time.time()
        if (
            not force
            and model is not None
            and current_time - last_model_refresh < MODEL_REFRESH_SECONDS
        ):
            return

        try:
            version_info = client.get_model_version_by_alias(
                name=MODEL_NAME, alias=MODEL_ALIAS
            )
            refresh_retraining_metrics()
            new_version = version_info.version

            # Load only when the alias points to a new version
            if model is None or model_version != new_version:
                model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
                new_model = mlflow.pyfunc.load_model(model_uri)

                model = new_model
                model_version = new_version

                MODEL_VERSION_INFO.clear()
                MODEL_VERSION_INFO.labels(version=str(new_version)).set(1)

                if version_info.creation_timestamp:

                    MODEL_LAST_TRAINING_TIMESTAMP.set(
                        version_info.creation_timestamp / 1000
                    )

                print(f"Loaded champion model version: {model_version}")

            last_model_refresh = current_time

        except Exception as exc:
            if model is None:
                raise RuntimeError(f"Could not load champion model: {exc}") from exc

            print(f"Model refresh failed; retaining existing model: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting DriftGuard API...")
    load_champion_model(force=True)
    print("DriftGuard API is ready!")

    yield

    print("Shutting down DriftGuard API...")


app = FastAPI(
    title="DriftGuard Machine Failure API",
    description="ML-powered predictive maintenance API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def prediction_metrics_middleware(request, call_next):

    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)
    start = time.perf_counter()
    response = await call_next(request)
    PREDICTION_REQUESTS.inc()
    PREDICTION_LATENCY.observe(time.perf_counter() - start)
    if response.status_code >= 400:
        PREDICTION_ERRORS.inc()

    return response


@app.get("/", tags=["General"])
def home():
    return {
        "service": "DriftGuard Machine Failure API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model is not None,
        "model_version": model_version,
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "predict": "/predict",
            "model_info": "/model-info",
            "metrics": "/metrics",
        },
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "DriftGuard Machine Failure API",
        "model_loaded": model is not None,
    }


ROOT_DIR = Path(__file__).resolve().parents[3]
REFERENCE_PATH = ROOT_DIR / "reports" / "reference_psi.json"

try:
    with open(REFERENCE_PATH) as file:
        REFERENCE_DISTRIBUTIONS = json.load(file)

except FileNotFoundError:
    REFERENCE_DISTRIBUTIONS = {}

feature_windows = {feature: deque(maxlen=200) for feature in REFERENCE_DISTRIBUTIONS}


def update_feature_drift(sensor):

    for feature, reference in REFERENCE_DISTRIBUTIONS.items():

        values = feature_windows[feature]
        values.append(float(getattr(sensor, feature)))

        # Wait for enough incoming observations.
        if len(values) < 50:
            continue

        edges = np.asarray(reference["edges"], dtype=float)
        expected = np.asarray(reference["proportions"], dtype=float)
        counts, _ = np.histogram(np.asarray(values), bins=edges)

        if len(counts) != len(expected):
            continue

        actual = (counts + 1) / (counts.sum() + len(counts))
        psi = np.sum((actual - expected) * np.log(actual / expected))

        FEATURE_PSI.labels(feature=feature).set(float(psi))
        FEATURE_DRIFT_ALERT.labels(feature=feature).set(1 if psi >= 0.2 else 0)


@app.post("/predict")
def predict_failure(sensor: MachineSensorInput):

    start_time = time.time()

    try:
        # Refresh model if necessary
        load_champion_model()

        if model is None:
            raise RuntimeError("Model is not loaded")

        # Convert input into DataFrame
        input_data = sensor_to_frame(sensor)
        update_feature_drift(sensor)

        # Generate prediction
        result = model.predict(input_data)
        failure_probability = float(result["failure_probability"].iloc[0])
        predicted_class = int(result["prediction"].iloc[0])

        # Risk classification
        if failure_probability < 0.30:
            risk = "LOW"
        elif failure_probability < 0.70:
            risk = "MEDIUM"
        else:
            risk = "HIGH"

        # Prometheus metrics
        PREDICTION_PROBABILITY.observe(failure_probability)

        PREDICTION_LATENCY.observe(time.time() - start_time)

        return {
            "failure_probability": failure_probability,
            "predicted_class": predicted_class,
            "prediction": ("Failure" if predicted_class == 1 else "Normal"),
            "risk_classification": risk,
            "model_version": model_version,
        }

    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/model-info")
def get_model_info():

    try:

        load_champion_model()

        if model is None:
            raise RuntimeError("Model is not loaded")

        version_info = client.get_model_version(
            name=MODEL_NAME,
            version=model_version,
        )

        return {
            "model_name": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "model_version": model_version,
            "run_id": version_info.run_id,
            "status": version_info.status,
        }

    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
