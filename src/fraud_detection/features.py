"""Prétraitement : transformations intégrées au pipeline scikit-learn.

Le prétraitement fait partie de l'artefact sauvegardé (model.joblib) : l'API
applique exactement les mêmes transformations qu'à l'entraînement, ce qui
évite le "training/serving skew".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class NegativeToNaN(BaseEstimator, TransformerMixin):
    """Remplace les valeurs négatives (code BAF des manquants) par NaN.

    LightGBM gère nativement les NaN : il apprend la meilleure branche pour
    les valeurs manquantes, ce qui est souvent informatif en fraude (ex. pas
    d'ancienneté bancaire déclarée).
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.columns or []:
            if col in X.columns:
                X[col] = X[col].astype(float).mask(X[col] < 0)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def feature_columns(params: dict, columns: list[str]) -> tuple[list[str], list[str]]:
    """Renvoie (numériques, catégorielles) parmi les colonnes disponibles."""
    data, feats = params["data"], params["features"]
    excluded = {data["target"], data["time_col"], *feats["drop"]}
    categorical = [c for c in feats["categorical"] if c in columns]
    numeric = [c for c in columns if c not in excluded and c not in categorical]
    return numeric, categorical


def build_preprocessor(params: dict, columns: list[str]) -> ColumnTransformer:
    numeric, categorical = feature_columns(params, columns)
    missing_cols = [c for c in params["features"]["missing_as_negative"] if c in numeric]
    return ColumnTransformer(
        transformers=[
            ("num", NegativeToNaN(missing_cols), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=0.001, sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def assemble_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    """Assemble un préprocesseur et un modèle déjà entraînés en un seul objet servable."""
    return Pipeline([("preprocessor", preprocessor), ("model", model)])
