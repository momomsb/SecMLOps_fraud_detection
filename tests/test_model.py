import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection.features import NegativeToNaN, build_preprocessor
from fraud_detection.metrics import threshold_at_fpr, threshold_metrics, tpr_at_fpr
from fraud_detection.train import train_model


def test_negative_to_nan():
    df = pd.DataFrame({"a": [-1, 0, 5], "b": [-1, 2, 3]})
    out = NegativeToNaN(["a"]).fit(df).transform(df)
    assert np.isnan(out.loc[0, "a"]) and out.loc[1, "a"] == 0
    assert out.loc[0, "b"] == -1  # colonne non listée : inchangée
    assert df.loc[0, "a"] == -1  # l'entrée n'est pas modifiée


def test_preprocessor_excludes_target_month_and_dropped_columns(params, splits):
    X = splits["train"]
    pre = build_preprocessor(params, list(X.columns)).set_output(transform="pandas")
    columns = set(pre.fit_transform(X).columns)
    assert not columns & {"fraud_bool", "month", "device_fraud_count"}


@pytest.mark.parametrize("target_fpr", [0.01, 0.05, 0.1])
def test_threshold_is_tight_and_respects_target_fpr(target_fpr):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    scores = rng.random(5000) + 0.5 * y
    thr = threshold_at_fpr(y, scores, target_fpr)
    fpr = threshold_metrics(y, scores, thr)["fpr"]
    assert fpr <= target_fpr
    assert fpr > target_fpr - 2 / (y == 0).sum()  # au plus près de la contrainte
    assert 0 < tpr_at_fpr(y, scores, target_fpr) <= 1


def test_threshold_flags_nobody_when_target_unreachable():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.1, 0.5, 0.2])  # le meilleur score est un client légitime
    thr = threshold_at_fpr(y, scores, 0.05)
    assert threshold_metrics(y, scores, thr)["fpr"] == 0
    json.dumps(thr, allow_nan=False)


def test_model_learns_signal_and_respects_constraint(trained, params):
    _, info = trained
    assert info["valid_metrics"]["roc_auc"] > 0.75
    assert info["valid_metrics"]["fpr"] <= params["evaluation"]["target_fpr"]


def test_training_is_reproducible(params, splits, trained):
    pipeline, info = trained
    again, info2 = train_model(params, splits["train"], splits["valid"])
    X = splits["test"].drop(columns=["fraud_bool"])
    assert np.array_equal(pipeline.predict_proba(X), again.predict_proba(X))
    assert info["threshold"] == info2["threshold"]


def test_model_handles_missing_and_unknown_values(trained, splits):
    pipeline, info = trained
    X = splits["test"][info["input_features"]].head(5).copy()
    X.loc[0, "bank_months_count"] = -1
    X.loc[1, "device_os"] = "android"  # catégorie jamais vue
    scores = pipeline.predict_proba(X)[:, 1]
    assert np.all((scores >= 0) & (scores <= 1))
