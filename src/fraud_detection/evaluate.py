"""Étape DVC `evaluate` : mesure du modèle sur les mois de test, jamais vus à l'entraînement.

- le seuil de décision est lu dans models/metadata.json, il n'est jamais recalculé ici :
  c'est la décision que la banque appliquerait en production ;
- métriques globales, puis mois par mois pour repérer une dégradation dans le temps ;
- équité selon l'âge : taux de faux positifs (FPR) et de détection (TPR) par groupe ;
- courbes ROC et PR écrites en CSV, affichées par `dvc plots show`.

Sorties :
- reports/eval_metrics.json   métriques globales et par mois
- reports/fairness.json       métriques par groupe d'âge et écarts entre groupes
- reports/roc_curve.csv       courbe ROC (fpr, tpr)
- reports/pr_curve.csv        courbe précision-rappel (recall, precision)
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_detection.config import (
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    load_params,
    resolve,
    write_json,
)
from fraud_detection.drift import feature_drift_report
from fraud_detection.metrics import ranking_metrics, threshold_metrics
from fraud_detection.security import (
    load_model_signing_key,
    model_signature_required,
    verify_model_integrity,
)

# Les courbes sont ramenées à une grille fixe : quelques centaines de points suffisent
# à les tracer, au lieu d'un point par score distinct (des centaines de milliers).
CURVE_POINTS = 201


def group_metrics(y_true, scores, threshold: float, target_fpr: float) -> dict:
    """Métriques d'un sous-ensemble (un mois, un groupe d'âge) au seuil fixé."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if len(y_true) == 0:
        return {"n": 0}
    out = {"n": int(len(y_true)), "fraud_rate": float(y_true.mean())}
    # Les AUC n'existent pas si le groupe ne contient qu'une seule classe
    if len(np.unique(y_true)) == 2:
        out.update(ranking_metrics(y_true, scores, target_fpr))
    out.update(threshold_metrics(y_true, scores, threshold))
    return out


def _ratio(a: float, b: float) -> float:
    """Plus petit sur plus grand : 1 = égalité parfaite entre les deux groupes."""
    high = max(a, b)
    return float(min(a, b) / high) if high > 0 else 1.0


def fairness_report(
    y_true, scores, attribute_values, threshold: float, target_fpr: float, fairness: dict
) -> dict:
    """Compare les erreurs du modèle de part et d'autre du seuil d'âge.

    Critère principal du papier BAF : l'égalité des FPR (predictive equality), c'est-à-dire
    que les clients légitimes de chaque groupe sont signalés à tort aussi souvent.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    cut = fairness["threshold"]
    protected = np.asarray(attribute_values) >= cut
    masks = {f"lt_{cut}": ~protected, f"ge_{cut}": protected}
    groups = {
        name: group_metrics(y_true[mask], scores[mask], threshold, target_fpr)
        for name, mask in masks.items()
    }
    young, old = groups[f"lt_{cut}"], groups[f"ge_{cut}"]
    return {
        "attribute": fairness["attribute"],
        "threshold": cut,
        "protected_group": f"ge_{cut}",
        "groups": groups,
        "fpr_ratio": _ratio(young.get("fpr", 0.0), old.get("fpr", 0.0)),
        "tpr_ratio": _ratio(young.get("recall", 0.0), old.get("recall", 0.0)),
        "fpr_diff": float(old.get("fpr", 0.0) - young.get("fpr", 0.0)),
        "tpr_diff": float(old.get("recall", 0.0) - young.get("recall", 0.0)),
    }


def roc_points(y_true, scores, n: int = CURVE_POINTS) -> pd.DataFrame:
    fpr, tpr, _ = roc_curve(y_true, scores)
    grid = np.linspace(0, 1, n)
    return pd.DataFrame({"fpr": grid, "tpr": np.interp(grid, fpr, tpr)}).round(6)


def pr_points(y_true, scores, n: int = CURVE_POINTS) -> pd.DataFrame:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    grid = np.linspace(0, 1, n)
    # recall est décroissant, alors que np.interp attend des abscisses croissantes
    curve = np.interp(grid, recall[::-1], precision[::-1])
    return pd.DataFrame({"recall": grid, "precision": curve}).round(6)


def evaluate_model(model, metadata: dict, test_df: pd.DataFrame, params: dict) -> dict:
    """Évalue le modèle sur le jeu de test avec le seuil de metadata.json."""
    target = params["data"]["target"]
    time_col = params["data"]["time_col"]
    fairness = params["evaluation"]["fairness"]
    threshold = metadata["threshold"]  # fixé sur la validation, jamais recalculé
    target_fpr = metadata["target_fpr"]

    months = sorted(int(m) for m in test_df[time_col].unique())
    expected = sorted(params["split"]["test_months"])
    if months != expected:
        raise ValueError(f"Mois du jeu de test {months}, attendus {expected}")

    y_true = test_df[target].to_numpy()
    scores = model.predict_proba(test_df[metadata["input_features"]])[:, 1]
    month_col = test_df[time_col].to_numpy()

    metrics = {
        "model_version": metadata.get("model_version"),
        "test_months": months,
        "test": group_metrics(y_true, scores, threshold, target_fpr),
        "per_month": {
            f"month_{m}": group_metrics(
                y_true[month_col == m], scores[month_col == m], threshold, target_fpr
            )
            for m in months
        },
    }
    report = fairness_report(
        y_true, scores, test_df[fairness["attribute"]], threshold, target_fpr, fairness
    )
    return {
        "metrics": metrics,
        "fairness": report,
        "roc": roc_points(y_true, scores),
        "pr": pr_points(y_true, scores),
    }


def main() -> None:
    params = load_params()
    processed = resolve(params["data"]["processed_dir"])
    reference_df = pd.read_parquet(processed / "train.parquet")
    test_df = pd.read_parquet(processed / "test.parquet")
    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    verify_model_integrity(
        MODEL_PATH,
        metadata,
        signing_key=load_model_signing_key(),
        require_signature=model_signature_required(),
    )
    model = joblib.load(MODEL_PATH)

    result = evaluate_model(model, metadata, test_df, params)

    write_json(result["metrics"], REPORTS_DIR / "eval_metrics.json")
    write_json(result["fairness"], REPORTS_DIR / "fairness.json")
    drift = feature_drift_report(
        reference_df,
        test_df,
        metadata["input_features"],
        params["features"]["categorical"],
        params["evaluation"]["drift_psi_threshold"],
        params["data"]["time_col"],
    )
    write_json(drift, REPORTS_DIR / "drift.json")
    result["roc"].to_csv(REPORTS_DIR / "roc_curve.csv", index=False, lineterminator="\n")
    result["pr"].to_csv(REPORTS_DIR / "pr_curve.csv", index=False, lineterminator="\n")

    t = result["metrics"]["test"]
    f = result["fairness"]
    print(
        f"Test {result['metrics']['test_months']} : ROC AUC={t['roc_auc']:.4f}  "
        f"PR AUC={t['pr_auc']:.4f}  rappel={t['recall']:.4f}  FPR={t['fpr']:.4f}  "
        f"seuil={t['threshold']:.4f}"
    )
    for name, g in result["metrics"]["per_month"].items():
        print(f"  {name} : rappel={g['recall']:.4f}  FPR={g['fpr']:.4f}")
    print(
        f"Équité ({f['attribute']}, seuil {f['threshold']}) : "
        f"ratio FPR={f['fpr_ratio']:.3f}  ratio TPR={f['tpr_ratio']:.3f}"
    )


if __name__ == "__main__":
    main()