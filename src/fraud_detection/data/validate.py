"""Étape DVC `validate` : contrôle qualité des données brutes avant tout entraînement.

Bloquant (code de sortie 1) : colonnes manquantes ou inattendues, catégories inconnues,
cible non binaire, mois absents ou hors plage, valeurs hors bornes ou non finies,
NaN inattendus, taux de fraude aberrant, ou empreinte différente du pointeur DVC.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fraud_detection.config import REPORTS_DIR, load_params, resolve, write_json
from fraud_detection.schema import (
    ALL_COLUMNS,
    CATEGORIES,
    MONTHS,
    NUMERIC_RANGES,
    TARGET,
    TIME_COL,
)

FRAUD_RATE_BOUNDS = (0.001, 0.2)
PII_COLUMN_NAMES = {
    "account_id",
    "address",
    "card_number",
    "credit_card",
    "customer_name",
    "customer_id",
    "date_of_birth",
    "dob",
    "email",
    "email_address",
    "first_name",
    "full_name",
    "iban",
    "ip_address",
    "last_name",
    "mobile_number",
    "passport",
    "phone_number",
    "ssn",
    "user_id",
}
PII_COLUMN_TOKENS = {"address", "email", "mobile", "name", "phone", "ssn", "passport", "iban"}


def _is_pii_column(column: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")
    return normalized in PII_COLUMN_NAMES or bool(set(normalized.split("_")) & PII_COLUMN_TOKENS)


def _check_columns(df: pd.DataFrame, errors: list[str]) -> None:
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Colonnes manquantes : {missing}")
    extra = [c for c in df.columns if c not in ALL_COLUMNS]
    if extra:
        pii = [column for column in extra if _is_pii_column(str(column))]
        if pii:
            errors.append(f"Colonnes personnelles interdites : {pii}")
        errors.append(f"Colonnes inattendues interdites par le schéma : {extra}")

    nulls = df[[c for c in ALL_COLUMNS if c in df.columns]].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        errors.append(f"Valeurs NaN (BAF code les manquants par -1) : {nulls.to_dict()}")


def _check_target(df: pd.DataFrame, errors: list[str]) -> None:
    bad = set(df[TARGET].dropna().unique().tolist()) - {0, 1}
    if bad:
        errors.append(f"La cible {TARGET} contient des valeurs non binaires : {sorted(bad)}")
        return
    rate = float(df[TARGET].mean())
    low, high = FRAUD_RATE_BOUNDS
    if not low <= rate <= high:
        errors.append(f"Taux de fraude aberrant : {rate:.4f}")


def _check_months(df: pd.DataFrame, errors: list[str]) -> None:
    found = set(df[TIME_COL].dropna().unique().tolist())
    out_of_range = sorted(found - set(MONTHS))
    if out_of_range:
        errors.append(f"{TIME_COL} : mois hors de [0, 7] : {out_of_range}")
    absent = sorted(set(MONTHS) - found)
    if absent:
        errors.append(f"{TIME_COL} : mois absents : {absent}")


def _check_values(df: pd.DataFrame, errors: list[str]) -> None:
    for col, (low, high) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            errors.append(f"{col} devrait être numérique (dtype={s.dtype})")
            continue
        non_finite = int((~np.isfinite(s.to_numpy(dtype=float))).sum())
        if non_finite:
            errors.append(f"{col} contient {non_finite} valeurs non finies")
        n_bad = 0
        if low is not None:
            n_bad += int((s < low).sum())
        if high is not None:
            n_bad += int((s > high).sum())
        if n_bad:
            errors.append(f"{col} : {n_bad} valeurs hors de [{low}, {high}]")

    for col, allowed in CATEGORIES.items():
        if col in df.columns:
            unknown = set(df[col].dropna().unique()) - set(allowed)
            if unknown:
                errors.append(f"{col} : {len(unknown)} catégories inconnues (valeurs masquées)")


def _stats(df: pd.DataFrame) -> dict:
    stats: dict = {"n_rows": len(df), "n_cols": df.shape[1]}
    if TARGET in df.columns:
        stats["fraud_rate"] = float(df[TARGET].mean())
        if TIME_COL in df.columns:
            by_month = df.groupby(TIME_COL)[TARGET].agg(["size", "mean"])
            stats["by_month"] = {
                int(month): {"n_rows": int(row["size"]), "fraud_rate": float(row["mean"])}
                for month, row in by_month.iterrows()
            }
    return stats


def _file_integrity(path: Path) -> dict:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
            md5.update(chunk)

    dvc_path = Path(str(path) + ".dvc")
    dvc_hash = None
    if dvc_path.exists():
        with dvc_path.open(encoding="utf-8") as file:
            dvc_data = yaml.safe_load(file)
        outputs = dvc_data.get("outs", []) if isinstance(dvc_data, dict) else []
        if outputs:
            dvc_hash = outputs[0].get("md5")

    return {
        "sha256": sha256.hexdigest(),
        "md5": md5.hexdigest(),
        "size_bytes": path.stat().st_size,
        "dvc_md5": dvc_hash,
    }


def validate(df: pd.DataFrame) -> dict:
    """Contrôle les données et renvoie {valid, errors, warnings, stats}."""
    if df.empty:
        return {"valid": False, "errors": ["Fichier vide"], "warnings": [], "stats": {"n_rows": 0}}

    errors: list[str] = []
    warnings: list[str] = []
    _check_columns(df, errors)
    if TARGET in df.columns:
        _check_target(df, errors)
    if TIME_COL in df.columns:
        _check_months(df, errors)
    _check_values(df, errors)
    return {"valid": not errors, "errors": errors, "warnings": warnings, "stats": _stats(df)}


def main() -> None:
    params = load_params()
    raw_path = resolve(params["data"]["raw_path"])
    report = validate(pd.read_csv(raw_path))
    integrity = _file_integrity(raw_path)
    report["integrity"] = integrity
    if integrity["dvc_md5"] and integrity["md5"] != integrity["dvc_md5"]:
        report["valid"] = False
        report["errors"].append(
            "L'empreinte MD5 du fichier ne correspond pas à son empreinte DVC."
        )
    write_json(report, REPORTS_DIR / "data_validation.json")

    for w in report["warnings"]:
        print(f"[WARN] {w}")
    for e in report["errors"]:
        print(f"[ERREUR] {e}")
    if not report["valid"]:
        sys.exit(1)
    stats = report["stats"]
    print(f"Données valides : {stats['n_rows']} lignes, fraude {stats['fraud_rate']:.3%}")


if __name__ == "__main__":
    main()
