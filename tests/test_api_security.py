import pytest
from pydantic import ValidationError

from api import main as api
from api.schemas import ApplicationInput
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


def test_prediction_log_rotates_and_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(api, "LOG_MAX_BYTES", 1)

    api.save_prediction("request-1", "model-1", "accept", 0)
    api.save_prediction("request-2", "model-1", "review", 0)

    assert api.LOG_PATH.exists()
    assert (tmp_path / "predictions.jsonl.1").exists()
