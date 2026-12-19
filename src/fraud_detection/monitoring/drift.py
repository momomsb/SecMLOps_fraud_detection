"""Étape DVC `drift` : détection de dérive par le Population Stability Index (PSI).

On compare la distribution de chaque variable, et du score du modèle, entre une référence
(les mois d'entraînement) et des données plus récentes : les mois de test dans le pipeline,
ou les demandes journalisées par l'API en production.

Lecture usuelle du PSI : < 0,1 stable, 0,1 à 0,25 à surveiller, >= 0,25 dérive.

Usage :
    python -m fraud_detection.monitoring.drift                # train contre test
    python -m fraud_detection.monitoring.drift --production   # train contre journal de l'API
    python -m fraud_detection.monitoring.drift --production --fail-on-alert  # code 1 si dérive

L'API ne journalise les variables des demandes que si API_LOG_FEATURES=true : sans cela,
--production n'a rien à comparer.

Sorties : reports/drift_report.json et .html, ou reports/drift_production.* avec --production.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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

PREDICTION_LOG = PROJECT_ROOT / "logs" / "predictions.jsonl"
EPS = 1e-4  # évite la division par zéro quand une classe est vide


def _psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    p = np.clip(ref_counts / max(ref_counts.sum(), 1), EPS, None)
    q = np.clip(cur_counts / max(cur_counts.sum(), 1), EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    ref, cur = ref.astype(str), cur.astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    return _psi_from_counts(
        ref.value_counts().reindex(categories, fill_value=0).to_numpy(),
        cur.value_counts().reindex(categories, fill_value=0).to_numpy(),
    )


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """PSI sur les quantiles de la référence, avec une classe dédiée aux valeurs manquantes."""
    ref, cur = ref.astype(float), cur.astype(float)
    ref_valid, cur_valid = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    if len(ref_valid) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref_valid, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:  # variable binaire ou presque constante
        return psi_categorical(ref, cur)
    edges[0], edges[-1] = -np.inf, np.inf
    return _psi_from_counts(
        np.append(np.histogram(ref_valid, edges)[0], ref.isna().sum()),
        np.append(np.histogram(cur_valid, edges)[0], cur.isna().sum()),
    )


def _entry(psi: float, monitoring: dict) -> dict:
    if psi >= monitoring["psi_alert"]:
        status = "alert"
    elif psi >= monitoring["psi_warning"]:
        status = "warning"
    else:
        status = "ok"
    return {"psi": round(psi, 5), "status": status}


def drift_report(params: dict, reference: pd.DataFrame, current: pd.DataFrame, model) -> dict:
    """Compare `current` à `reference`, variable par variable puis sur le score du modèle."""
    monitoring, feats = params["monitoring"], params["features"]
    excluded = {params["data"]["target"], params["data"]["time_col"], *feats["drop"]}
    columns = [c for c in reference.columns if c not in excluded]
    absent = [c for c in columns if c not in current.columns]
    if absent:
        raise ValueError(f"Variables absentes des données à comparer : {absent}")

    def values(df: pd.DataFrame, col: str) -> pd.Series:
        if col in feats["missing_as_negative"]:
            return df[col].astype(float).mask(df[col] < 0)
        return df[col]

    features = {}
    for col in columns:
        ref, cur = values(reference, col), values(current, col)
        if col in feats["categorical"]:
            psi = psi_categorical(ref, cur)
        else:
            psi = psi_numeric(ref, cur, monitoring["psi_bins"])
        features[col] = _entry(psi, monitoring)

    ref_scores = pd.Series(model.predict_proba(reference[columns])[:, 1])
    cur_scores = pd.Series(model.predict_proba(current[columns])[:, 1])
    score = {
        **_entry(psi_numeric(ref_scores, cur_scores, monitoring["psi_bins"]), monitoring),
        "mean_reference": float(ref_scores.mean()),
        "mean_current": float(cur_scores.mean()),
    }

    statuses = [f["status"] for f in features.values()]
    return {
        "n_reference": len(reference),
        "n_current": len(current),
        "summary": {
            # Sur trop peu de lignes, le PSI mesure surtout le hasard
            "enough_data": len(current) >= monitoring["min_rows"],
            "n_alert": statuses.count("alert"),
            "n_warning": statuses.count("warning"),
            "score_status": score["status"],
            "drift_detected": "alert" in statuses or score["status"] == "alert",
        },
        "score": score,
        "features": dict(sorted(features.items(), key=lambda kv: -kv[1]["psi"])),
    }


def to_html(report: dict) -> str:
    colors = {"ok": "#2e7d32", "warning": "#b45309", "alert": "#c62828"}
    labels = {"ok": "stable", "warning": "à surveiller", "alert": "dérive"}

    def status(value: str) -> str:
        return f'<b style="color:{colors[value]}">{labels[value]}</b>'

    rows = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td>{f['psi']:.4f}</td><td>{status(f['status'])}</td></tr>"
        for name, f in report["features"].items()
    )
    summary, score = report["summary"], report["score"]
    warning = (
        ""
        if summary["enough_data"]
        else "<p><b>Trop peu de données : ces résultats ne sont pas fiables.</b></p>\n"
    )
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Rapport de dérive</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; color: #222; }}
table {{ border-collapse: collapse; width: 100%; }}
td, th {{ border-bottom: 1px solid #ddd; padding: 6px 8px; text-align: left; }}
th {{ background: #f5f5f5; }}
</style></head><body>
<h1>Rapport de dérive (PSI)</h1>
<p>Référence : {report["n_reference"]} lignes. Données récentes : {report["n_current"]} lignes.</p>
{warning}<p>Score du modèle : PSI = {score["psi"]:.4f}, {status(score["status"])}
(score moyen : {score["mean_reference"]:.4f} puis {score["mean_current"]:.4f}).</p>
<p>Variables : {summary["n_alert"]} en dérive, {summary["n_warning"]} à surveiller.</p>
<table>
<tr><th>Variable</th><th>PSI</th><th>Statut</th></tr>
{rows}
</table>
<p>PSI inférieur à 0,1 : stable. De 0,1 à 0,25 : à surveiller. Au-delà : dérive.</p>
</body></html>
"""


def load_prediction_log(path: Path) -> pd.DataFrame:
    """Lit les demandes journalisées par l'API, y compris dans les fichiers archivés (.1, .2...)."""
    files = [path, *path.parent.glob(f"{path.name}.*")]
    files = [file for file in files if file.exists()]
    if not files:
        raise SystemExit(f"Journal introuvable : {path}. L'API a-t-elle reçu des demandes ?")
    lines = [line for file in files for line in file.read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in lines if line.strip()]
    # Par défaut, l'API ne conserve pas les variables des demandes
    features = [record["features"] for record in records if "features" in record]
    if not features:
        raise SystemExit("Journal sans variables : lancer l'API avec API_LOG_FEATURES=true.")
    return pd.DataFrame(features)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--production", action="store_true", help="comparer au journal de l'API et non au test"
    )
    parser.add_argument("--fail-on-alert", action="store_true", help="code de sortie 1 si dérive")
    args = parser.parse_args(argv)

    params = load_params()
    processed = resolve(params["data"]["processed_dir"])
    reference = pd.read_parquet(processed / "train.parquet")
    if args.production:
        current, name = load_prediction_log(PREDICTION_LOG), "drift_production"
    else:
        current, name = pd.read_parquet(processed / "test.parquet"), "drift_report"

    verify_model_integrity(
        MODEL_PATH,
        json.loads(METADATA_PATH.read_text(encoding="utf-8")),
        signing_key=load_model_signing_key(),
        require_signature=model_signature_required(),
    )
    report = drift_report(params, reference, current, joblib.load(MODEL_PATH))
    write_json(report, REPORTS_DIR / f"{name}.json")
    (REPORTS_DIR / f"{name}.html").write_text(to_html(report), encoding="utf-8", newline="\n")

    summary, score = report["summary"], report["score"]
    print(
        f"Dérive sur {report['n_current']} demandes : {summary['n_alert']} variable(s) en alerte, "
        f"{summary['n_warning']} à surveiller, score du modèle : {score['status']} "
        f"(PSI {score['psi']:.4f})"
    )
    for feature, f in list(report["features"].items())[:5]:
        print(f"  {feature:35s} {f['psi']:.4f}  {f['status']}")
    if not summary["enough_data"]:
        print(f"[WARN] Moins de {params['monitoring']['min_rows']} demandes : résultat peu fiable")
    elif args.fail_on_alert and summary["drift_detected"]:
        print("Dérive détectée : analyser les variables en alerte, réentraîner si nécessaire")
        sys.exit(1)


if __name__ == "__main__":
    main()
