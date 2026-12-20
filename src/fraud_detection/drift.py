"""Population stability index reports for tabular input drift."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _psi(reference_counts: np.ndarray, current_counts: np.ndarray) -> float:
    if reference_counts.sum() == 0 or current_counts.sum() == 0:
        raise ValueError("Le PSI exige des observations de référence et de comparaison.")
    bins = len(reference_counts)
    reference = (reference_counts + 1e-6) / (reference_counts.sum() + bins * 1e-6)
    current = (current_counts + 1e-6) / (current_counts.sum() + bins * 1e-6)
    return float(np.sum((current - reference) * np.log(current / reference)))


def population_stability_index(
    reference: pd.Series, current: pd.Series, categorical: bool = False
) -> float:
    if categorical:
        reference_values = reference.astype("string").fillna("__missing__")
        current_values = current.astype("string").fillna("__missing__")
        categories = sorted(set(reference_values) | set(current_values))
        reference_counts = reference_values.value_counts().reindex(categories, fill_value=0)
        current_counts = current_values.value_counts().reindex(categories, fill_value=0)
        return _psi(reference_counts.to_numpy(), current_counts.to_numpy())

    reference_values = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
    current_values = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)
    reference_finite = reference_values[np.isfinite(reference_values)]
    current_finite = current_values[np.isfinite(current_values)]
    if not len(reference_finite) or not len(current_finite):
        raise ValueError("Le PSI numérique exige des valeurs finies dans les deux jeux.")

    quantiles = np.unique(np.quantile(reference_finite, np.linspace(0, 1, 11)))
    edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
    reference_counts = np.histogram(reference_finite, bins=edges)[0]
    current_counts = np.histogram(current_finite, bins=edges)[0]
    reference_missing = len(reference_values) - len(reference_finite)
    current_missing = len(current_values) - len(current_finite)
    return _psi(
        np.append(reference_counts, reference_missing),
        np.append(current_counts, current_missing),
    )


def feature_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
    threshold: float = 0.2,
    time_col: str = "month",
) -> dict:
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Le seuil PSI doit être supérieur à zéro.")
    missing = [
        feature for feature in features if feature not in reference or feature not in current
    ]
    if missing:
        raise ValueError(f"Variables absentes pour le calcul de dérive : {missing}")

    categorical = set(categorical_features)

    def compare(reference_rows: pd.DataFrame, current_rows: pd.DataFrame) -> dict:
        report = {}
        for feature in features:
            psi = population_stability_index(
                reference_rows[feature],
                current_rows[feature],
                categorical=feature in categorical,
            )
            report[feature] = {"psi": psi, "drift_detected": psi >= threshold}
        return report

    result = {
        "threshold": threshold,
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "features": compare(reference, current),
    }
    if time_col in current.columns:
        result["per_month"] = {
            str(month): compare(reference, month_rows)
            for month, month_rows in current.groupby(time_col, sort=True)
        }
    return result
