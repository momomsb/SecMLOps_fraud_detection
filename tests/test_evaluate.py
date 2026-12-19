import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection.drift import feature_drift_report, population_stability_index
from fraud_detection.evaluate import evaluate_model, group_metrics


def _metadata(params, info, threshold=None):
    return {
        "model_version": "test",
        "threshold": info["threshold"] if threshold is None else threshold,
        "target_fpr": params["evaluation"]["target_fpr"],
        "input_features": info["input_features"],
    }


@pytest.fixture(scope="module")
def evaluation(trained, splits, params):
    pipeline, info = trained
    return evaluate_model(pipeline, _metadata(params, info), splits["test"], params)


def test_threshold_comes_from_metadata_and_is_not_recomputed(trained, splits, params):
    pipeline, info = trained
    result = evaluate_model(pipeline, _metadata(params, info, 0.1234), splits["test"], params)
    assert result["metrics"]["test"]["threshold"] == 0.1234
    for month in result["metrics"]["per_month"].values():
        assert month["threshold"] == 0.1234


def test_per_month_covers_exactly_the_test_months(evaluation, splits, params):
    per_month = evaluation["metrics"]["per_month"]
    assert set(per_month) == {f"month_{m}" for m in params["split"]["test_months"]}
    assert sum(m["n"] for m in per_month.values()) == len(splits["test"])


def test_refuses_data_outside_test_months(trained, splits, params):
    pipeline, info = trained
    with pytest.raises(ValueError, match="Mois du jeu de test"):
        evaluate_model(pipeline, _metadata(params, info), splits["valid"], params)


def test_age_groups_partition_the_test_set(evaluation, splits):
    fairness = evaluation["fairness"]
    assert sum(g["n"] for g in fairness["groups"].values()) == len(splits["test"])
    assert 0 <= fairness["fpr_ratio"] <= 1
    assert 0 <= fairness["tpr_ratio"] <= 1


def test_reports_are_valid_json(evaluation):
    json.dumps(evaluation["metrics"], allow_nan=False)
    json.dumps(evaluation["fairness"], allow_nan=False)


def test_curves_are_bounded_and_on_a_fixed_grid(evaluation):
    roc, pr = evaluation["roc"], evaluation["pr"]
    assert list(roc.columns) == ["fpr", "tpr"] and list(pr.columns) == ["recall", "precision"]
    for values in (roc["fpr"], roc["tpr"], pr["recall"], pr["precision"]):
        assert values.between(0, 1).all()
    assert roc["fpr"].is_monotonic_increasing and roc["tpr"].is_monotonic_increasing
    assert roc["tpr"].iloc[-1] == 1


def test_group_with_single_class_has_no_auc():
    out = group_metrics(np.zeros(10), np.linspace(0, 1, 10), 0.5, 0.05)
    assert "roc_auc" not in out
    assert out["fpr"] == 0.5
    assert group_metrics([], [], 0.5, 0.05) == {"n": 0}


def test_population_stability_index_detects_numeric_shift():
    reference = np.linspace(0, 1, 1000)
    shifted = np.linspace(2, 3, 1000)

    assert population_stability_index(
        pd.Series(reference),
        pd.Series(shifted),
    ) > 0.2


def test_feature_drift_report_includes_months_and_categories():
    reference = pd.DataFrame({"income": [0.1, 0.2, 0.3], "device_os": ["windows"] * 3})
    current = pd.DataFrame(
        {"income": [0.8, 0.9], "device_os": ["linux", "linux"], "month": [6, 7]}
    )
    report = feature_drift_report(
        reference, current, ["income", "device_os"], ["device_os"], threshold=0.2
    )

    assert report["features"]["income"]["drift_detected"]
    assert set(report["per_month"]) == {"6", "7"}