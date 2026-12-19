
"""API FastAPI de détection de fraude."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from api.schemas import (
    ApplicationInput,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from fraud_detection import __version__
from fraud_detection.config import METADATA_PATH, MODEL_PATH, PROJECT_ROOT
from fraud_detection.security import (
    load_model_signing_key,
    model_signature_required,
    verify_model_integrity,
)

# ---------------------------------------------------------------------
# Fichiers et variables globales
# ---------------------------------------------------------------------

LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
LOG_LOCK = Lock()
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5
# Les variables client et le score ne sont journalisés que sur demande explicite.
LOG_FEATURES = os.environ.get("API_LOG_FEATURES", "false").strip().lower() in {"true", "1"}


class FixedWindowRateLimiter:
    def __init__(self, limit: int, window_seconds: int = 60):
        if limit < 1 or window_seconds < 1:
            raise ValueError("La limite et la fenêtre de requêtes doivent être positives.")
        self.limit = limit
        self.window_seconds = window_seconds
        self._windows: dict[str, tuple[float, int]] = {}
        self._lock = Lock()

    def retry_after(self, client_id: str, now: float | None = None) -> int | None:
        current = monotonic() if now is None else now
        with self._lock:
            window = self._windows.get(client_id)
            if window is None:
                if len(self._windows) >= 10_000:
                    self._windows = {
                        key: value
                        for key, value in self._windows.items()
                        if current - value[0] < self.window_seconds
                    }
                    if len(self._windows) >= 10_000:
                        return self.window_seconds
                self._windows[client_id] = (current, 1)
                return None
            if current - window[0] >= self.window_seconds:
                self._windows[client_id] = (current, 1)
                return None

            started, count = window
            if count >= self.limit:
                return max(1, int(self.window_seconds - (current - started)))

            self._windows[client_id] = (started, count + 1)
            return None


RATE_LIMITER = FixedWindowRateLimiter(
    int(os.environ.get("API_RATE_LIMIT_PER_MINUTE", "120"))
)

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

API_REQUESTS_TOTAL = Counter(
    "fraud_api_requests_total",
    "Nombre de requêtes API par endpoint et classe de statut",
    ["endpoint", "status"],
)

RATE_LIMITED_TOTAL = Counter(
    "fraud_api_rate_limited_total",
    "Nombre de requêtes rejetées par la limitation de débit",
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

    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)

    if "input_features" not in metadata or "threshold" not in metadata:
        raise RuntimeError("metadata.json ne contient pas les informations nécessaires.")

    verify_model_integrity(
        MODEL_PATH,
        metadata,
        signing_key=load_model_signing_key(),
        require_signature=model_signature_required(),
    )
    model = joblib.load(MODEL_PATH)

    app.state.model = model
    app.state.metadata = metadata

    yield

    model = None
    metadata = None


app = FastAPI(
    title="Fraud Detection API",
    description="API de prédiction de fraude à l'ouverture de compte.",
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def apply_api_security_controls(request: Request, call_next):
    request_id = uuid4().hex
    request.state.request_id = request_id

    if request.url.path in {"/predict", "/predict/batch"}:
        client_id = request.client.host if request.client else "unknown"
        retry_after = RATE_LIMITER.retry_after(client_id)
        if retry_after is not None:
            RATE_LIMITED_TOTAL.inc()
            response = JSONResponse(
                status_code=429,
                content={"detail": "Trop de requêtes. Réessayez plus tard."},
                headers={"Retry-After": str(retry_after)},
            )
        else:
            response = await call_next(request)
    else:
        response = await call_next(request)

    status_class = f"{response.status_code // 100}xx"
    known_endpoints = {
        "/health",
        "/metrics",
        "/model-info",
        "/predict",
        "/predict/batch",
    }
    endpoint = request.url.path if request.url.path in known_endpoints else "other"
    API_REQUESTS_TOTAL.labels(endpoint=endpoint, status=status_class).inc()
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------
# Fonctions internes
# ---------------------------------------------------------------------

def rotate_log() -> None:
    """Décale predictions.jsonl vers .1, .1 vers .2, etc. La plus ancienne est supprimée."""

    for backup in range(LOG_BACKUP_COUNT, 0, -1):
        source = LOG_PATH if backup == 1 else Path(f"{LOG_PATH}.{backup - 1}")
        if source.exists():
            source.replace(Path(f"{LOG_PATH}.{backup}"))


def save_predictions(
    request_id: str,
    predictions: list[PredictionResponse],
    applications: list[dict],
) -> None:
    """Ajoute les prédictions au journal JSONL, une ligne par demande.

    Par défaut, ni les variables client ni le score ne sont conservés. API_LOG_FEATURES=true
    les ajoute : `monitoring.drift --production` en a besoin.
    """

    timestamp = datetime.now(UTC).isoformat()
    lines = []

    for index, (prediction, features) in enumerate(zip(predictions, applications, strict=True)):
        record = {
            "timestamp": timestamp,
            "request_id": request_id,
            "item_index": index,
            "model_version": prediction.model_version,
            "decision": prediction.decision,
        }
        if LOG_FEATURES:
            record |= {"features": features, "score": prediction.fraud_score}
        lines.append(json.dumps(record, ensure_ascii=True) + "\n")

    content = "".join(lines)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_LOCK:
        # Le contenu est en ASCII : un caractère vaut un octet
        if LOG_PATH.exists() and LOG_PATH.stat().st_size + len(content) > LOG_MAX_BYTES:
            rotate_log()
        with open(LOG_PATH, "a", encoding="utf-8") as file:
            file.write(content)


def predict_applications(
    applications: list[ApplicationInput], request_id: str
) -> list[PredictionResponse]:
    """Calcule les scores de fraude en un seul appel au modèle, quel que soit le nombre."""

    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible.")

    features = [application.model_dump() for application in applications]

    # Le modèle utilise 29 variables.
    # device_fraud_count est accepté par l'API, mais exclu de l'entraînement.
    try:
        dataframe = pd.DataFrame(features)[metadata["input_features"]]
    except KeyError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Variables absentes des données du modèle : {exc.args[0]}",
        ) from exc

    start = perf_counter()

    try:
        scores = [float(score) for score in model.predict_proba(dataframe)[:, 1]]
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur pendant la prédiction.",
        ) from exc

    # Durée d'un appel au modèle : une observation par requête, lot ou demande seule.
    INFERENCE_SECONDS.observe(perf_counter() - start)

    threshold = float(metadata["threshold"])
    predictions = []

    for score in scores:
        decision = "review" if score >= threshold else "accept"
        PREDICTIONS_TOTAL.labels(decision=decision).inc()
        FRAUD_SCORE.observe(score)
        predictions.append(
            PredictionResponse(
                fraud_score=score,
                threshold=threshold,
                decision=decision,
                model_version=metadata["model_version"],
            )
        )

    save_predictions(request_id, predictions, features)

    return predictions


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
def predict(application: ApplicationInput, request: Request):
    """Prédit le risque de fraude d'une demande."""

    return predict_applications([application], request.state.request_id)[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(batch: BatchPredictionRequest, request: Request):
    """Prédit le risque de fraude pour plusieurs demandes."""

    predictions = predict_applications(batch.applications, request.state.request_id)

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
