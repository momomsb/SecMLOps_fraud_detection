import json

import pytest
from pydantic import ValidationError

from api import main as api
from api.schemas import ApplicationInput, PredictionResponse
from fraud_detection.data.synthetic import make_synthetic


def test_rate_limiter_limits_requests_per_client():
    limiter = api.FixedWindowRateLimiter(limit=2, window_seconds=60)

    assert limiter.retry_after("client-1", now=10) is None
    assert limiter.retry_after("client-1", now=11) is None
    assert limiter.retry_after("client-1", now=12) > 0
    assert limiter.retry_after("client-2", now=12) is None
    assert limiter.retry_after("client-1", now=70) is None


def test_api_schema_rejects_non_finite_values():
    application = make_synthetic(n_rows=1, seed=7).drop(columns=["fraud_bool", "month"])
    data = application.iloc[0].to_dict()
    data["income"] = float("nan")

    with pytest.raises(ValidationError):
        ApplicationInput(**data)


def prediction(decision="accept"):
    return PredictionResponse(
        fraud_score=0.1, threshold=0.2, decision=decision, model_version="model-1"
    )


def test_prediction_log_rotates_and_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(api, "LOG_MAX_BYTES", 1)

    for i in range(api.LOG_BACKUP_COUNT + 3):
        api.save_predictions(f"request-{i}", [prediction()], [{"income": 0.5}])

    backups = {path.name for path in tmp_path.iterdir()} - {"predictions.jsonl"}
    assert api.LOG_PATH.exists()
    assert backups == {f"predictions.jsonl.{i}" for i in range(1, api.LOG_BACKUP_COUNT + 1)}


@pytest.mark.parametrize("enabled", [False, True])
def test_client_features_are_logged_only_on_request(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(api, "LOG_FEATURES", enabled)

    api.save_predictions("request-1", [prediction(), prediction("review")], [{"income": 0.5}] * 2)

    records = [json.loads(line) for line in api.LOG_PATH.read_text().splitlines()]
    assert [r["item_index"] for r in records] == [0, 1]
    assert [r["decision"] for r in records] == ["accept", "review"]
    assert all(("features" in r) is enabled and ("score" in r) is enabled for r in records)
