"""Étape DVC `train` : prétraitement, entraînement LightGBM et choix du seuil de décision.

- early stopping sur le mois de validation ;
- seuil choisi sur la validation pour respecter la contrainte FPR <= target_fpr ;
- les mois de test ne sont jamais lus ici.

Sorties :
- models/model.joblib             pipeline scikit-learn complet (prétraitement + modèle)
- models/metadata.json            seuil, variables attendues, métriques de validation
- reports/train_metrics.json      métriques DVC (`dvc metrics show`)
- reports/feature_importance.csv  gain de chaque variable
"""

from __future__ import annotations

import joblib
import lightgbm as lgb
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from fraud_detection.config import (
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    load_params,
    resolve,
    write_json,
)
from fraud_detection.features import assemble_pipeline, build_preprocessor, feature_columns
from fraud_detection.metrics import ranking_metrics, threshold_at_fpr, threshold_metrics
from fraud_detection.security import (
    load_model_signing_key,
    model_signature,
    model_signature_required,
    sha256_file,
)


def train_model(
    params: dict, train_df: pd.DataFrame, valid_df: pd.DataFrame
) -> tuple[Pipeline, dict]:
    """Entraîne le pipeline et renvoie (pipeline, infos d'entraînement)."""
    target = params["data"]["target"]
    target_fpr = params["evaluation"]["target_fpr"]
    X_train, y_train = train_df.drop(columns=[target]), train_df[target]
    X_valid, y_valid = valid_df.drop(columns=[target]), valid_df[target]

    preprocessor = build_preprocessor(params, list(X_train.columns)).set_output(transform="pandas")
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_valid = preprocessor.transform(X_valid)

    # metric="auc" remplace la logloss par défaut : l'early stopping ne suit que l'AUC.
    # Avec scale_pos_weight, la logloss se dégrade dès les premiers arbres alors que le
    # classement s'améliore encore : l'entraînement s'arrêterait presque tout de suite.
    model = LGBMClassifier(**{"metric": "auc", **params["model"]["params"]})
    model.fit(
        Xt_train,
        y_train,
        eval_X=Xt_valid,
        eval_y=y_valid,
        callbacks=[
            lgb.early_stopping(params["model"]["early_stopping_rounds"], verbose=False),
            lgb.log_evaluation(0),
        ],
    )

    pipeline = assemble_pipeline(preprocessor, model)
    valid_scores = pipeline.predict_proba(X_valid)[:, 1]
    threshold = threshold_at_fpr(y_valid, valid_scores, target_fpr)

    importance = (
        pd.DataFrame(
            {
                "feature": model.feature_name_,
                "importance": model.booster_.feature_importance("gain"),
            }
        )
        .sort_values("importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    numeric, categorical = feature_columns(params, list(X_train.columns))
    info = {
        "threshold": threshold,
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "valid_metrics": {
            **ranking_metrics(y_valid, valid_scores, target_fpr),
            **threshold_metrics(y_valid, valid_scores, threshold),
        },
        "importance": importance,
        "input_features": numeric + categorical,
    }
    return pipeline, info


def main() -> None:
    signing_key = load_model_signing_key()
    if model_signature_required() and not signing_key:
        raise RuntimeError("MODEL_REQUIRE_SIGNATURE=true exige MODEL_SIGNING_KEY.")

    params = load_params()
    processed = resolve(params["data"]["processed_dir"])
    train_df = pd.read_parquet(processed / "train.parquet")
    valid_df = pd.read_parquet(processed / "valid.parquet")

    pipeline, info = train_model(params, train_df, valid_df)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    model_sha256 = sha256_file(MODEL_PATH)
    metadata = {
        # Version tirée du contenu, pas de la date : mêmes données, code et paramètres
        # donnent la même version, et `dvc repro` reste reproductible.
        "model_version": model_sha256[:12],
        "model_sha256": model_sha256,
        "model_signature_algorithm": "HMAC-SHA256" if signing_key else None,
        "model_signature": None,
        "threshold": info["threshold"],
        "target_fpr": params["evaluation"]["target_fpr"],
        "train_months": params["split"]["train_months"],
        "valid_months": params["split"]["valid_months"],
        "best_iteration": info["best_iteration"],
        "input_features": info["input_features"],
        "valid_metrics": info["valid_metrics"],
    }
    if signing_key:
        metadata["model_signature"] = model_signature(metadata, signing_key)
    write_json(metadata, METADATA_PATH)
    write_json(info["valid_metrics"], REPORTS_DIR / "train_metrics.json")
    info["importance"].to_csv(
        REPORTS_DIR / "feature_importance.csv", index=False, lineterminator="\n"
    )

    vm = info["valid_metrics"]
    print(
        f"Validation : ROC AUC={vm['roc_auc']:.4f}  PR AUC={vm['pr_auc']:.4f}  "
        f"rappel={vm['recall']:.4f}  FPR={vm['fpr']:.4f}  seuil={info['threshold']:.4f}  "
        f"({info['best_iteration']} arbres)"
    )


if __name__ == "__main__":
    main()
