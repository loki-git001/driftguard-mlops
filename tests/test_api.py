import os
import tempfile
from types import SimpleNamespace

import mlflow.pyfunc

os.environ["MLFLOW_TRACKING_URI"] = (
    f"sqlite:///{tempfile.gettempdir()}/driftguard_ci.db"
)

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from driftguard_mlops.api import main as api


class FakeModel:
    def predict(self, input_data):
        return pd.DataFrame({"failure_probability": [0.25], "prediction": [0]})


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "load_champion_model", lambda force=False: None)
    monkeypatch.setattr(
        api.client,
        "get_model_version",
        lambda name, version: SimpleNamespace(run_id="test-run-123", status="READY"),
    )
    monkeypatch.setattr(api, "model", FakeModel())
    monkeypatch.setattr(api, "model_version", "1")

    with TestClient(api.app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint(client):
    payload = {
        "type": "L",
        "air_temp": 300.1,
        "process_temp": 310.1,
        "rotational_speed": 1500,
        "torque": 40.0,
        "tool_wear": 10,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "Normal"


def test_invalid_prediction_input(client):
    response = client.post("/predict", json={"type": "INVALID", "air_temp": -10})
    assert response.status_code == 422


def test_model_information(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_version"] == "1"


def test_model_loading(monkeypatch):
    fake_model = FakeModel()
    monkeypatch.setattr(
        api.client,
        "get_model_version_by_alias",
        lambda **kwargs: SimpleNamespace(version="2", creation_timestamp=1800000000000),
    )
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: fake_model)
    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr(api, "model_version", None)

    api.load_champion_model(force=True)
    assert api.model is fake_model
    assert api.model_version == "2"
