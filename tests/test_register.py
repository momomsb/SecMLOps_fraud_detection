import copy

import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from fraud_detection.evaluate import evaluate_model
from fraud_detection.register import (
    decide_promotion,
    flatten_metrics,
    flatten_params,
    log_and_register,
    setup_experiment,
)

RULES = {"max_test_fpr": 0.06, "min_test_roc_auc": 0.85}


@pytest.fixture
def mlflow_params(params, tmp_path):
    """MLflow branché sur une base temporaire ; règles assouplies pour les données synthétiques."""
    p = copy.deepcopy(params)
    p["mlflow"]["promotion"] = {"max_test_fpr": 1.0, "min_test_roc_auc": 0.0}
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    setup_experiment(uri, p["mlflow"]["experiment_name"], tmp_path / "artifacts")
    return p


@pytest.fixture(scope="module")
def inputs(trained, splits, params):
    pipeline, info = trained
    metadata = {
        "model_version": "test",
        "threshold": info["threshold"],
        "target_fpr": params["evaluation"]["target_fpr"],
        "input_features": info["input_features"],
        "best_iteration": info["best_iteration"],
    }
    result = evaluate_model(pipeline, metadata, splits["test"], params)
    reports = {
        "train": info["valid_metrics"],
        "eval": result["metrics"],
        "fairness": result["fairness"],
        "drift": {"features": {"income": {"psi": 0.1, "drift_detected": False}}},
    }
    example = splits["test"][info["input_features"]].head(50)
    return pipeline, metadata, reports, example


def test_flatten_metrics_keeps_only_numbers():
    d = {"a": 1, "b": {"c": 0.5, "d": "texte", "e": [6, 7]}, "f": True}
    assert flatten_metrics(d, "p_") == {"p_a": 1.0, "p_b_c": 0.5}


def test_flatten_params_uses_dotted_names():
    assert flatten_params({"model": {"params": {"num_leaves": 31}}}) == {
        "model.params.num_leaves": "31"
    }


@pytest.mark.parametrize(
    ("test_metrics", "champion", "expected"),
    [
        ({"fpr": 0.05, "roc_auc": 0.89}, None, True),
        ({"fpr": 0.07, "roc_auc": 0.89}, None, False),  # trop de faux positifs
        ({"fpr": 0.05, "roc_auc": 0.80}, None, False),  # AUC sous le minimum
        ({"fpr": 0.05, "roc_auc": 0.88}, {"test_roc_auc": 0.89}, False),  # moins bon
        ({"fpr": 0.05, "roc_auc": 0.90}, {"test_roc_auc": 0.89}, True),
    ],
)
def test_decide_promotion(test_metrics, champion, expected):
    promoted, reason = decide_promotion(test_metrics, champion, RULES)
    assert promoted is expected and reason


def test_decide_promotion_blocks_missing_or_weak_fairness():
    rules = {**RULES, "min_age_fpr_ratio": 0.25}
    test_metrics = {"fpr": 0.05, "roc_auc": 0.89}

    assert not decide_promotion(test_metrics, None, rules)[0]
    assert not decide_promotion(
        test_metrics, None, rules, {"fpr_ratio": 0.2}
    )[0]
    assert decide_promotion(test_metrics, None, rules, {"fpr_ratio": 0.3})[0]


def test_first_model_is_logged_registered_and_reloadable(inputs, mlflow_params):
    pipeline, metadata, reports, example = inputs
    name = mlflow_params["mlflow"]["registered_model_name"]

    summary = log_and_register(pipeline, metadata, reports, mlflow_params, example)

    assert summary["version"] == 1 and summary["promoted"]
    assert set(summary["aliases"]) == {"candidate", "champion"}
    run = MlflowClient().get_run(summary["run_id"])
    assert run.data.metrics["test_roc_auc"] == reports["eval"]["test"]["roc_auc"]
    assert run.data.metrics["valid_roc_auc"] == reports["train"]["roc_auc"]
    assert run.data.params["threshold"] == str(metadata["threshold"])

    loaded = mlflow.sklearn.load_model(f"models:/{name}@champion")
    assert np.allclose(loaded.predict_proba(example), pipeline.predict_proba(example))


def test_worse_model_stays_candidate(inputs, mlflow_params):
    pipeline, metadata, reports, example = inputs
    name = mlflow_params["mlflow"]["registered_model_name"]
    first = log_and_register(pipeline, metadata, reports, mlflow_params, example)

    worse = copy.deepcopy(reports)
    worse["eval"]["test"]["roc_auc"] -= 0.1
    second = log_and_register(pipeline, metadata, worse, mlflow_params, example)

    assert second["version"] == first["version"] + 1
    assert not second["promoted"]
    client = MlflowClient()
    assert str(client.get_model_version_by_alias(name, "champion").version) == "1"
    assert str(client.get_model_version_by_alias(name, "candidate").version) == "2"