
"""API FastAPI de détection de fraude."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from fraud_detection.config import METADATA_PATH, MODEL_PATH, PROJECT_ROOT

from api.schemas import (
    ApplicationInput,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionResponse,
)


# ---------------------------------------------------------------------
# Fichiers et variables globales
# ---------------------------------------------------------------------

LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
LOG_LOCK = Lock()

# Objets chargés au démarrage de l'API.
model = None
metadata = None


# ---------------------------------------------------------------------
# Métriques Prometheus
# ---------------------------------------------------------------------

PREDICTIONS_TOTAL = Counter(
    "fraud_predictions_total",
    "Nombre total de prédictions effectuées",
    ["decision"],
)

FRAUD_SCORE = Histogram(
    "fraud_score",
    "Distribution des scores de fraude",
    buckets=(0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0),
)

INFERENCE_SECONDS = Histogram(
    "fraud_inference_seconds",
    "Durée des prédictions en secondes",
)


# ---------------------------------------------------------------------
# Chargement du modèle
# ---------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle et ses métadonnées au démarrage."""

    global model, metadata

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Modèle introuvable : {MODEL_PATH}. Vérifiez que DVC a récupéré le modèle."
        )

    if not METADATA_PATH.exists():
        raise RuntimeError(
            f"Métadonnées introuvables : {METADATA_PATH}."
        )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)

    if "input_features" not in metadata or "threshold" not in metadata:
        raise RuntimeError("metadata.json ne contient pas les informations nécessaires.")

    app.state.model = model
    app.state.metadata = metadata

    yield

    model = None
    metadata = None


app = FastAPI(
    title="Fraud Detection API",
    description="API de prédiction de fraude à l'ouverture de compte.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------
# Fonctions internes
# ---------------------------------------------------------------------

def save_prediction(features: dict, score: float) -> None:
    """Ajoute une prédiction au journal JSONL."""

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": features,
        "score": score,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_LOCK:
        with open(LOG_PATH, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def predict_application(application: ApplicationInput) -> PredictionResponse:
    """Calcule le score de fraude pour une demande."""

    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible.")

    features = application.model_dump()

    # Le modèle utilise 29 variables.
    # device_fraud_count est accepté par l'API, mais exclu de l'entraînement.
    input_features = metadata["input_features"]

    try:
        row = {name: features[name] for name in input_features}
    except KeyError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Variable absente des données du modèle : {exc.args[0]}",
        ) from exc

    dataframe = pd.DataFrame([row])

    start = perf_counter()

    try:
        score = float(model.predict_proba(dataframe)[0, 1])
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur pendant la prédiction.",
        ) from exc

    duration = perf_counter() - start

    threshold = float(metadata["threshold"])
    decision = "review" if score >= threshold else "accept"

    # Mise à jour des métriques.
    PREDICTIONS_TOTAL.labels(decision=decision).inc()
    FRAUD_SCORE.observe(score)
    INFERENCE_SECONDS.observe(duration)

    # Une ligne JSONL par demande évaluée.
    save_prediction(features, score)

    return PredictionResponse(
        fraud_score=score,
        threshold=threshold,
        decision=decision,
        model_version=metadata["model_version"],
    )


# ---------------------------------------------------------------------
# Routes HTTP
# ---------------------------------------------------------------------

@app.get("/health")
def health():
    """Vérifie que l'API et le modèle sont disponibles."""

    loaded = model is not None and metadata is not None

    return {
        "status": "ok" if loaded else "unavailable",
        "model_loaded": loaded,
    }


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    """Retourne les informations du modèle chargé."""

    if metadata is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible.")

    return ModelInfoResponse(
        model_version=metadata["model_version"],
        threshold=float(metadata["threshold"]),
        input_features=metadata["input_features"],
        metrics=metadata.get("valid_metrics", {}),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(application: ApplicationInput):
    """Prédit le risque de fraude d'une demande."""

    return predict_application(application)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    """Prédit le risque de fraude pour plusieurs demandes."""

    predictions = [
        predict_application(application)
        for application in request.applications
    ]

    return BatchPredictionResponse(
        predictions=predictions,
        total=len(predictions),
    )


@app.get("/metrics")
def metrics():
    """Expose les métriques au format Prometheus."""

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
