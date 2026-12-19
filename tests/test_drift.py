import json
import re

import numpy as np
import pandas as pd
import pytest
from prometheus_client import generate_latest

import api.main  # noqa: F401  (déclare les métriques Prometheus de l'API)
from api.schemas import PredictionResponse
from fraud_detection.config import PROJECT_ROOT
from fraud_detection.monitoring.drift import (
    drift_report,
    load_prediction_log,
    psi_categorical,
    psi_numeric,
    to_html,
)


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=20_000)), pd.Series(rng.normal(size=20_000))
    assert psi_numeric(a, b) < 0.01


def test_psi_detects_numeric_shift():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=20_000)), pd.Series(rng.normal(1.0, size=20_000))
    assert psi_numeric(a, b) > 0.25


def test_psi_detects_more_missing_values():
    a = pd.Series(np.arange(1000.0))
    b = a.mask(a < 400)
    assert psi_numeric(a, b) > 0.25


@pytest.mark.parametrize("psi", [psi_categorical, psi_numeric])
def test_psi_detects_new_mix_on_binary_variable(psi):
    a, b = pd.Series([0] * 900 + [1] * 100), pd.Series([0] * 300 + [1] * 700)
    assert psi(a, a) == 0
    assert psi(a, b) > 0.25


def test_report_is_stable_without_drift_and_flags_the_shifted_feature(params, splits, trained):
    model, _ = trained
    reference, current = splits["train"], splits["test"].copy()
    report = drift_report(params, reference, current, model)
    assert not report["summary"]["drift_detected"]
    assert not set(report["features"]) & {"fraud_bool", "month", "device_fraud_count"}

    current["credit_risk_score"] += 150
    report = drift_report(params, reference, current, model)
    assert next(iter(report["features"])) == "credit_risk_score"  # trié par PSI
    assert report["features"]["credit_risk_score"]["status"] == "alert"
    assert report["summary"]["drift_detected"] and report["summary"]["n_alert"] == 1
    assert "credit_risk_score" in to_html(report)
    json.dumps(report, allow_nan=False)


def test_small_sample_is_marked_as_unreliable(params, splits, trained):
    report = drift_report(params, splits["train"], splits["test"].head(50), trained[0])
    assert not report["summary"]["enough_data"]
    assert "Trop peu de données" in to_html(report)


def test_prediction_log_can_be_compared(params, splits, trained, tmp_path, monkeypatch):
    """Le journal écrit par l'API est lisible par la détection de dérive."""
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(api.main, "LOG_PATH", log)
    sent = splits["test"].drop(columns=["fraud_bool", "month"]).head(600)
    applications = sent.to_dict(orient="records")
    prediction = PredictionResponse(
        fraud_score=0.1, threshold=0.2, decision="accept", model_version="model-1"
    )

    # Par défaut, le journal ne contient pas les variables : message clair, pas de KeyError
    api.main.save_predictions("request-1", [prediction], applications[:1])
    with pytest.raises(SystemExit, match="API_LOG_FEATURES"):
        load_prediction_log(log)

    monkeypatch.setattr(api.main, "LOG_FEATURES", True)
    api.main.save_predictions("request-2", [prediction] * 300, applications[:300])
    api.main.rotate_log()
    api.main.save_predictions("request-3", [prediction] * 300, applications[300:])

    current = load_prediction_log(log)
    assert len(current) == 600
    assert drift_report(params, splits["train"], current, trained[0])["summary"]["enough_data"]


def test_report_refuses_missing_feature(params, splits, trained):
    current = splits["test"].drop(columns=["income"])
    with pytest.raises(ValueError, match="income"):
        drift_report(params, splits["train"], current, trained[0])


def test_dashboard_only_uses_metrics_exposed_by_the_api():
    """Renommer une métrique de l'API viderait le tableau de bord sans aucune erreur."""
    path = PROJECT_ROOT / "configs" / "grafana" / "dashboards" / "fraud-api.json"
    panels = json.loads(path.read_text(encoding="utf-8"))["panels"]
    used = {m for p in panels for t in p["targets"] for m in re.findall(r"fraud_\w+", t["expr"])}
    families = set(re.findall(r"^# TYPE (\S+)", generate_latest().decode(), flags=re.M))
    assert used
    assert {re.sub(r"_bucket$", "", m) for m in used} <= families
