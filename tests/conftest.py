import copy

import pytest

from fraud_detection.config import load_params
from fraud_detection.data.split import temporal_split
from fraud_detection.data.synthetic import make_synthetic
from fraud_detection.train import train_model


@pytest.fixture(scope="session")
def params():
    p = copy.deepcopy(load_params())
    p["model"]["params"].update(n_estimators=100, n_jobs=1)  # rapide sur peu de données
    p["model"]["early_stopping_rounds"] = 10
    return p


@pytest.fixture(scope="session")
def raw_df():
    # Taux de fraude plus élevé que le réel pour avoir assez de positifs sur peu de lignes
    return make_synthetic(n_rows=16_000, fraud_rate=0.05, seed=1)


@pytest.fixture(scope="session")
def splits(raw_df, params):
    return temporal_split(raw_df, params["split"])


@pytest.fixture(scope="session")
def trained(params, splits):
    return train_model(params, splits["train"], splits["valid"])
