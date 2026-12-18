"""Étape DVC `validate` : contrôle qualité des données brutes avant tout entraînement.

Bloquant (code de sortie 1) : colonnes manquantes, cible non binaire, mois absents ou
hors plage, valeurs hors bornes, NaN inattendus, taux de fraude aberrant.
Non bloquant (warnings) : catégories inconnues, colonnes en plus.
"""

from __future__ import annotations

import sys

import pandas as pd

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


def _check_columns(df: pd.DataFrame, errors: list[str], warnings: list[str]) -> None:
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Colonnes manquantes : {missing}")
    extra = [c for c in df.columns if c not in ALL_COLUMNS]
    if extra:
        warnings.append(f"Colonnes inattendues (ignorées) : {extra}")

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


def _check_values(df: pd.DataFrame, errors: list[str], warnings: list[str]) -> None:
    for col, (low, high) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            errors.append(f"{col} devrait être numérique (dtype={s.dtype})")
            continue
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
                warnings.append(f"{col} : catégories inconnues {sorted(unknown)}")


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


def validate(df: pd.DataFrame) -> dict:
    """Contrôle les données et renvoie {valid, errors, warnings, stats}."""
    if df.empty:
        return {"valid": False, "errors": ["Fichier vide"], "warnings": [], "stats": {"n_rows": 0}}

    errors: list[str] = []
    warnings: list[str] = []
    _check_columns(df, errors, warnings)
    if TARGET in df.columns:
        _check_target(df, errors)
    if TIME_COL in df.columns:
        _check_months(df, errors)
    _check_values(df, errors, warnings)
    return {"valid": not errors, "errors": errors, "warnings": warnings, "stats": _stats(df)}


def main() -> None:
    params = load_params()
    report = validate(pd.read_csv(resolve(params["data"]["raw_path"])))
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
