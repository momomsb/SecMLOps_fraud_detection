"""Générateur de données synthétiques au format BAF.

Il ne remplace pas le vrai dataset : il sert aux tests unitaires et à vérifier le
pipeline en quelques secondes, sans avoir à récupérer Base.csv.

Usage (écrit à côté du vrai fichier, pour ne pas l'écraser) :
    python -m fraud_detection.data.synthetic --rows 50000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fraud_detection.config import resolve
from fraud_detection.schema import ALL_COLUMNS, CATEGORIES


def make_synthetic(n_rows: int = 20_000, fraud_rate: float = 0.011, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows
    y = (rng.random(n) < fraud_rate).astype(int)

    def missing(values: np.ndarray, p: float) -> np.ndarray:
        values = values.astype(float)
        values[rng.random(n) < p] = -1
        return values

    df = pd.DataFrame(
        {
            "fraud_bool": y,
            # Les mois avancent avec l'index, comme dans le vrai fichier
            "month": np.sort(rng.integers(0, 8, n)),
            "income": rng.choice(np.round(np.arange(0.1, 1.0, 0.1), 1), n),
            "name_email_similarity": np.clip(rng.beta(2, 2, n) - 0.25 * y, 0, 1),
            "prev_address_months_count": missing(rng.integers(5, 300, n), 0.7),
            "current_address_months_count": missing(rng.integers(0, 400, n), 0.01),
            "customer_age": rng.choice([10, 20, 30, 40, 50, 60, 70, 80, 90], n)
            + 10 * y * rng.integers(0, 2, n),
            "days_since_request": rng.exponential(1.0, n),
            "intended_balcon_amount": rng.normal(8, 20, n),
            "zip_count_4w": rng.integers(1, 6000, n),
            "velocity_6h": rng.normal(5600, 3000, n),
            "velocity_24h": rng.normal(4800, 1500, n).clip(0),
            "velocity_4w": rng.normal(4850, 900, n).clip(0),
            "bank_branch_count_8w": rng.integers(0, 2400, n),
            "date_of_birth_distinct_emails_4w": rng.poisson(9 - 3 * y, n),
            "credit_risk_score": rng.normal(130, 70, n) + 60 * y,
            "email_is_free": (rng.random(n) < 0.5 + 0.2 * y).astype(int),
            "phone_home_valid": (rng.random(n) < 0.42 - 0.2 * y).astype(int),
            "phone_mobile_valid": (rng.random(n) < 0.89).astype(int),
            "bank_months_count": missing(rng.integers(1, 32, n), 0.25),
            "has_other_cards": (rng.random(n) < 0.22 - 0.1 * y).astype(int),
            "proposed_credit_limit": rng.choice([200, 500, 1000, 1500, 2000], n)
            * (1 + y * rng.integers(0, 2, n)),
            "foreign_request": (rng.random(n) < 0.025).astype(int),
            "session_length_in_minutes": missing(rng.exponential(7.5, n), 0.002),
            "keep_alive_session": (rng.random(n) < 0.58 - 0.25 * y).astype(int),
            "device_distinct_emails_8w": missing(
                rng.choice([0, 1, 2], n, p=[0.03, 0.94, 0.03]), 0.0004
            ),
            "device_fraud_count": np.zeros(n, dtype=int),
            "payment_type": rng.choice(CATEGORIES["payment_type"], n),
            "employment_status": rng.choice(CATEGORIES["employment_status"], n),
            "housing_status": np.where(y == 1, "BA", rng.choice(CATEGORIES["housing_status"], n)),
            "source": rng.choice(CATEGORIES["source"], n, p=[0.99, 0.01]),
            "device_os": np.where(
                (y == 1) & (rng.random(n) < 0.5), "windows", rng.choice(CATEGORIES["device_os"], n)
            ),
        }
    )
    return df[ALL_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--fraud-rate", type=float, default=0.011)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/raw/synthetic.csv")
    args = parser.parse_args()

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic(args.rows, args.fraud_rate, args.seed).to_csv(out, index=False)
    print(f"{args.rows} lignes synthétiques écrites dans {out}")


if __name__ == "__main__":
    main()
