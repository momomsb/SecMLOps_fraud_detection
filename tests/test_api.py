
"""Tests automatisés de l'API FastAPI."""

import json

import pytest
from fastapi.testclient import TestClient

from api import main as api
from fraud_detection.config import MODEL_PATH
from fraud_detection.data.synthetic import make_synthetic

# Ces tests démarrent l'API avec le vrai modèle, récupéré par `dvc pull`.
# En CI, ils tournent dans le job `pipeline`, après le téléchargement du modèle.
pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle absent : lancer dvc pull")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Démarre l'API avec le vrai modèle et un journal temporaire."""

    api.LOG_PATH = tmp_path_factory.mktemp("api_logs") / "predictions.jsonl"

    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def sample_application():
    """Génère une demande valide avec les 30 variables."""

    df = make_synthetic(n_rows=1, seed=42)
    return df.drop(columns=["fraud_bool", "month"]).iloc[0].to_dict()


def read_logs():
    """Lit les prédictions enregistrées dans le journal JSONL."""

    if not api.LOG_PATH.exists():
        return []

    with open(api.LOG_PATH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    assert response.json()["model_version"] == api.metadata["model_version"]
    assert len(response.json()["input_features"]) == 29


def test_predict(client, sample_application):
    response = client.post("/predict", json=sample_application)

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["fraud_score"] <= 1
    assert result["decision"] in ["accept", "review"]
    assert result["model_version"] == api.metadata["model_version"]


def test_predict_writes_jsonl(client, sample_application):
    previous_count = len(read_logs())

    response = client.post("/predict", json=sample_application)

    assert response.status_code == 200

    logs = read_logs()

    assert len(logs) == previous_count + 1
    assert "timestamp" in logs[-1]
    assert "request_id" in logs[-1]
    assert "decision" in logs[-1]
    assert "model_version" in logs[-1]
    assert "features" not in logs[-1]
    assert "score" not in logs[-1]


def test_predict_batch(client):
    df = make_synthetic(n_rows=3, seed=123)
    applications = df.drop(columns=["fraud_bool", "month"]).to_dict(
        orient="records"
    )

    previous_count = len(read_logs())

    response = client.post(
        "/predict/batch",
        json={"applications": applications},
    )

    assert response.status_code == 200
    assert response.json()["total"] == 3
    assert len(response.json()["predictions"]) == 3
    assert len(read_logs()) == previous_count + 3


def test_batch_calls_model_once_and_matches_single_predictions(client, monkeypatch):
    df = make_synthetic(n_rows=20, seed=7)
    applications = df.drop(columns=["fraud_bool", "month"]).to_dict(orient="records")
    singles = [client.post("/predict", json=a).json() for a in applications]

    calls = []
    real_model = api.model

    class SpyModel:
        def predict_proba(self, X):
            calls.append(len(X))
            return real_model.predict_proba(X)

    monkeypatch.setattr(api, "model", SpyModel())
    response = client.post("/predict/batch", json={"applications": applications})

    assert calls == [20]  # un seul appel pour tout le lot
    batch = response.json()["predictions"]
    assert [p["decision"] for p in batch] == [p["decision"] for p in singles]
    assert [p["fraud_score"] for p in batch] == pytest.approx([p["fraud_score"] for p in singles])


def test_reject_invalid_application(client, sample_application):
    sample_application["income"] = 2.0

    previous_count = len(read_logs())

    response = client.post("/predict", json=sample_application)

    assert response.status_code == 422
    assert len(read_logs()) == previous_count


def test_reject_batch_over_1000(client):
    df = make_synthetic(n_rows=1, seed=123)
    application = df.drop(columns=["fraud_bool", "month"]).iloc[0].to_dict()

    applications = [application] * 1001

    previous_count = len(read_logs())

    response = client.post(
        "/predict/batch",
        json={"applications": applications},
    )

    assert response.status_code == 422
    assert len(read_logs()) == previous_count


def test_metrics(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "fraud_predictions_total" in response.text
    assert "fraud_score" in response.text
    assert "fraud_inference_seconds" in response.text


def test_prediction_response_has_security_headers(client, sample_application):
    response = client.post("/predict", json=sample_application)

    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
