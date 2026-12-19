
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
    version="1.0.0",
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

def save_prediction(
    request_id: str, model_version: str, decision: str, item_index: int
) -> None:
    """Journalise le minimum nécessaire sans conserver les variables client."""

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "request_id": request_id,
        "item_index": item_index,
        "model_version": model_version,
        "decision": decision,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=True) + "\n"

    with LOG_LOCK:
        log_size = LOG_PATH.stat().st_size if LOG_PATH.exists() else 0
        if log_size + len(line.encode("utf-8")) > LOG_MAX_BYTES:
            for backup in range(LOG_BACKUP_COUNT, 0, -1):
                source = LOG_PATH if backup == 1 else Path(f"{LOG_PATH}.{backup - 1}")
                destination = Path(f"{LOG_PATH}.{backup}")
                if backup == LOG_BACKUP_COUNT and destination.exists():
                    destination.unlink()
                if source.exists():
                    source.replace(destination)
        with open(LOG_PATH, "a", encoding="utf-8") as file:
            file.write(line)


def predict_application(
    application: ApplicationInput, request_id: str, item_index: int = 0
) -> PredictionResponse:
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

    save_prediction(request_id, metadata["model_version"], decision, item_index)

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
def predict(application: ApplicationInput, request: Request):
    """Prédit le risque de fraude d'une demande."""

    return predict_application(application, request.state.request_id)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(batch: BatchPredictionRequest, request: Request):
    """Prédit le risque de fraude pour plusieurs demandes."""

    predictions = [
        predict_application(application, request.state.request_id, index)
        for index, application in enumerate(batch.applications)
    ]

    return BatchPredictionResponse(
        predictions=predictions,
        total=len(batch.applications),
    )


@app.get("/metrics")
def metrics():
    """Expose les métriques au format Prometheus."""

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
