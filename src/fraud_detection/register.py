"""Étape DVC `register` : suivi MLflow de l'entraînement et registre de modèles.

Une exécution MLflow (run) par passage du pipeline, qui regroupe :
- les paramètres (params.yaml, seuil, nombre d'arbres) ;
- les métriques de validation (mois 5), de test (mois 6 et 7) et d'équité ;
- les rapports en artefacts, et le modèle avec sa signature d'entrée.

Le modèle et ses empreintes sont enregistrés dans le registre sous une nouvelle version :
- l'alias `candidate` désigne toujours la dernière version ;
- l'alias `champion` (production) ne passe à la nouvelle version que si elle respecte les
  règles de params.yaml et fait au moins aussi bien que le champion actuel.

Sortie : reports/mlflow_run.json (run, version, alias).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from fraud_detection.config import (
    METADATA_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    load_params,
    resolve,
    write_json,
)
from fraud_detection.security import (
    load_model_signing_key,
    model_signature_required,
    verify_model_integrity,
)

ARTIFACT_ROOT = PROJECT_ROOT / "mlartifacts"
REPORT_FILES = [
    METADATA_PATH,
    REPORTS_DIR / "data_validation.json",
    REPORTS_DIR / "feature_importance.csv",
    REPORTS_DIR / "fairness.json",
    REPORTS_DIR / "drift.json",
    REPORTS_DIR / "roc_curve.csv",
    REPORTS_DIR / "pr_curve.csv",
]
# MLflow sauvegarde les modèles scikit-learn au format skops, qui refuse de recharger les
# classes qu'il ne connaît pas. Celles-ci sont sûres : le prétraitement du projet et LightGBM.
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "fraud_detection.features.NegativeToNaN",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]

def tracking_uri(mlflow_params: dict) -> str:
    """URI de suivi : la variable MLFLOW_TRACKING_URI l'emporte sur params.yaml.

    Un chemin SQLite relatif est rendu absolu par rapport à la racine du projet.
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI") or mlflow_params["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix) :]).is_absolute():
        uri = prefix + resolve(uri[len(prefix) :]).as_posix()
    return uri


def setup_experiment(uri: str, experiment_name: str, artifact_root: Path = ARTIFACT_ROOT) -> str:
    """Configure MLflow en mode local ou avec un serveur distant."""
    mlflow.set_tracking_uri(uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)

    if experiment is None:
        if uri.startswith(("http://", "https://")):
            # Le serveur MLflow gère lui-même le stockage des artefacts.
            experiment_id = mlflow.create_experiment(experiment_name)
        else:
            # En mode local, on conserve le dossier mlartifacts du projet.
            experiment_id = mlflow.create_experiment(
                experiment_name,
                artifact_location=Path(artifact_root).resolve().as_uri()
            )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def flatten_metrics(d: dict, prefix: str = "") -> dict[str, float]:
    """Aplatit un dictionnaire imbriqué en métriques MLflow, en ne gardant que les nombres."""
    out: dict[str, float] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten_metrics(value, f"{name}_"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def flatten_params(d: dict, prefix: str = "") -> dict[str, str]:
    """Aplatit params.yaml en paramètres MLflow (`model.params.num_leaves`, etc.)."""
    out: dict[str, str] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten_params(value, f"{name}."))
        else:
            out[name] = str(value)
    return out


def decide_promotion(
    test_metrics: dict,
    champion_metrics: dict | None,
    rules: dict,
    fairness_metrics: dict | None = None,
) -> tuple[bool, str]:
    """Décide si la nouvelle version devient champion. Renvoie (décision, raison)."""
    if test_metrics["fpr"] > rules["max_test_fpr"]:
        return False, f"FPR test {test_metrics['fpr']:.4f} > {rules['max_test_fpr']}"
    if test_metrics["roc_auc"] < rules["min_test_roc_auc"]:
        return False, f"ROC AUC test {test_metrics['roc_auc']:.4f} < {rules['min_test_roc_auc']}"
    minimum_fpr_ratio = rules.get("min_age_fpr_ratio")
    if minimum_fpr_ratio is not None:
        fpr_ratio = fairness_metrics.get("fpr_ratio") if fairness_metrics else None
        if fpr_ratio is None or fpr_ratio < minimum_fpr_ratio:
            actual = "absent" if fpr_ratio is None else f"{fpr_ratio:.4f}"
            return False, f"Ratio d'équité FPR {actual} < {minimum_fpr_ratio}"
    if champion_metrics is not None:
        best = champion_metrics.get("test_roc_auc", float("-inf"))
        if test_metrics["roc_auc"] < best:
            return False, f"ROC AUC test {test_metrics['roc_auc']:.4f} < champion {best:.4f}"
    return True, "règles respectées"


def champion_metrics(client: MlflowClient, model_name: str) -> dict | None:
    """Métriques du run qui a produit le champion actuel, ou None s'il n'y en a pas."""
    try:
        version = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        return None
    return client.get_run(version.run_id).data.metrics


def log_and_register(
    model,
    metadata: dict,
    reports: dict,
    params: dict,
    example: pd.DataFrame,
    artifacts: list[Path] | tuple = (),
    tags: dict | None = None,
) -> dict:
    """Crée le run MLflow, enregistre le modèle et place les alias. Renvoie un résumé.

    `reports` contient les sorties des étapes précédentes : données, entraînement, évaluation,
    équité et dérive.
    """
    cfg = params["mlflow"]
    model_name = cfg["registered_model_name"]
    client = MlflowClient()
    previous_champion = champion_metrics(client, model_name)

    with mlflow.start_run(run_name=f"lgbm-{metadata.get('model_version', 'dev')}") as run:
        mlflow.set_tags(tags or {})
        mlflow.log_params(
            {
                **flatten_params(
                    {k: params[k] for k in ("split", "features", "model", "evaluation")}
                ),
                "threshold": metadata["threshold"],
                "best_iteration": metadata.get("best_iteration"),
            }
        )
        mlflow.log_metrics(
            {
                **flatten_metrics(reports["train"], "valid_"),
                **flatten_metrics(reports["eval"]["test"], "test_"),
                **flatten_metrics(reports["eval"]["per_month"]),
                **flatten_metrics(reports["fairness"], "fairness_"),
                **flatten_metrics(reports["drift"], "drift_"),
            }
        )
        for path in artifacts:
            if Path(path).exists():
                mlflow.log_artifact(str(path), artifact_path="reports")

        # pyfunc_predict_fn : un modèle chargé en pyfunc renvoie les probabilités, et non
        # une classe au seuil 0,5, qui n'est pas le seuil de décision du projet.
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict_proba(example)),
            registered_model_name=model_name,
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

    version = str(info.registered_model_version)
    client.set_model_version_tag(model_name, version, "threshold", str(metadata["threshold"]))
    client.set_model_version_tag(
        model_name, version, "model_version", str(metadata.get("model_version"))
    )
    if metadata.get("model_sha256"):
        client.set_model_version_tag(
            model_name, version, "model_sha256", str(metadata["model_sha256"])
        )
    if metadata.get("model_signature"):
        client.set_model_version_tag(
            model_name, version, "model_signature", str(metadata["model_signature"])
        )

    promoted, reason = decide_promotion(
        reports["eval"]["test"],
        previous_champion,
        cfg["promotion"],
        reports.get("fairness"),
    )
    client.set_registered_model_alias(model_name, "candidate", version)
    aliases = ["candidate"]
    if promoted:
        client.set_registered_model_alias(model_name, "champion", version)
        aliases.append("champion")

    return {
        "run_id": run.info.run_id,
        "experiment": cfg["experiment_name"],
        "registered_model": model_name,
        "version": int(version),
        "aliases": aliases,
        "promoted": promoted,
        "reason": reason,
    }


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


def data_md5(params: dict) -> str:
    """Empreinte DVC du jeu de données brut, lue dans Base.csv.dvc."""
    dvc_file = resolve(params["data"]["raw_path"] + ".dvc")
    if not dvc_file.exists():
        return "unknown"
    with open(dvc_file, encoding="utf-8") as f:
        return yaml.safe_load(f)["outs"][0]["md5"]


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    params = load_params()
    cfg = params["mlflow"]
    setup_experiment(tracking_uri(cfg), cfg["experiment_name"])

    metadata = _read_json(METADATA_PATH)
    verify_model_integrity(
        MODEL_PATH,
        metadata,
        signing_key=load_model_signing_key(),
        require_signature=model_signature_required(),
    )
    model = joblib.load(MODEL_PATH)
    reports = {
        "train": _read_json(REPORTS_DIR / "train_metrics.json"),
        "data_validation": _read_json(REPORTS_DIR / "data_validation.json"),
        "eval": _read_json(REPORTS_DIR / "eval_metrics.json"),
        "fairness": _read_json(REPORTS_DIR / "fairness.json"),
        "drift": _read_json(REPORTS_DIR / "drift.json"),
    }
    test_df = pd.read_parquet(resolve(params["data"]["processed_dir"]) / "test.parquet")
    example = test_df[metadata["input_features"]].head(100)
    tags = {
        "model_version": str(metadata.get("model_version")),
        "git_commit": git_commit(),
        "data_md5": data_md5(params),
        "data_sha256": reports["data_validation"]["integrity"]["sha256"],
        "model_sha256": metadata["model_sha256"],
    }

    summary = log_and_register(model, metadata, reports, params, example, REPORT_FILES, tags)
    write_json(summary, REPORTS_DIR / "mlflow_run.json")

    print(
        f"Run {summary['run_id']} : {summary['registered_model']} version {summary['version']} "
        f"(alias : {', '.join(summary['aliases'])}) - {summary['reason']}"
    )


if __name__ == "__main__":
    main()