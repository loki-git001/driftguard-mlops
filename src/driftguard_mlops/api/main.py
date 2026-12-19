import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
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

PREDICTION_COUNTER = Counter(
    "driftguard_predictions_total",
    "Total number of predictions",
)
PREDICTION_LATENCY = Histogram(
    "driftguard_prediction_latency_seconds",
    "Time taken to generate predictions",
)
FAILURE_PREDICTIONS = Counter(
    "driftguard_failure_predictions_total",
    "Number of predicted machine failures",
)
IN_PROGRESS_PREDICTIONS = Gauge(
    "driftguard_predictions_in_progress",
    "Number of prediction requests currently being processed",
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

            new_version = version_info.version

            # Load only when the alias points to a new version
            if model is None or model_version != new_version:
                model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
                new_model = mlflow.pyfunc.load_model(model_uri)

                model = new_model
                model_version = new_version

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
    lifespan=lifespan
)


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


@app.post("/predict")
@IN_PROGRESS_PREDICTIONS.track_inprogress()
def predict_failure(sensor: MachineSensorInput):

    start_time = time.time()

    try:
        # Refresh model if necessary
        load_champion_model()

        if model is None:
            raise RuntimeError("Model is not loaded")

        # Convert input into DataFrame
        input_data = pd.DataFrame([sensor.model_dump()])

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
        PREDICTION_COUNTER.inc()

        if predicted_class == 1:
            FAILURE_PREDICTIONS.inc()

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
