"""Contract tests for the prediction API, run against the committed model."""
import os
from pathlib import Path

import pytest

os.environ["MODELS_DIR"] = str(Path(__file__).resolve().parents[1] / "serving" / "models")

from app import app, preprocess_passenger  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)
PASSENGER = {"Pclass": 1, "Sex": "female", "Age": 30.0, "SibSp": 0, "Parch": 0, "Fare": 100.0, "Embarked": "C"}


def test_health_reports_a_loaded_model():
    body = client.get("/").json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_returns_the_full_contract():
    response = client.post("/predict", json=PASSENGER)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"survived", "survival_probability", "prediction_confidence", "passenger_profile"}
    assert body["survived"] in (0, 1)
    assert 0 <= body["survival_probability"] <= 1


def test_batch_matches_single_predictions():
    single = client.post("/predict", json=PASSENGER).json()
    batch = client.post("/predict-batch", json=[PASSENGER, PASSENGER]).json()
    assert batch["count"] == 2
    assert all(row["prediction"] == single for row in batch["predictions"])


def test_missing_field_is_rejected():
    response = client.post("/predict", json={"Pclass": 1})
    assert response.status_code == 422


@pytest.mark.parametrize(("sibsp", "parch", "size", "alone"), [(0, 0, 1, 1), (1, 2, 4, 0)])
def test_family_features(sibsp, parch, size, alone):
    row = preprocess_passenger({**PASSENGER, "SibSp": sibsp, "Parch": parch}).iloc[0]
    assert row["FamilySize"] == size
    assert row["IsAlone"] == alone
