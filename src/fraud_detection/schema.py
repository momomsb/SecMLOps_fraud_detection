"""Schéma du dataset BAF (Base.csv) : colonnes, types et bornes attendues.

Sert à la fois à la validation des données (étape `validate`) et à la
génération de données synthétiques pour les tests.
"""

from __future__ import annotations

TARGET = "fraud_bool"
TIME_COL = "month"
MONTHS = range(8)  # le dataset couvre 8 mois, numérotés de 0 à 7

# Valeurs possibles des variables catégorielles (anonymisées par Feedzai)
CATEGORIES: dict[str, list[str]] = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["windows", "other", "linux", "macintosh", "x11"],
}

# Variables numériques : (min, max) plausibles, None = non borné.
# Les bornes basses incluent -1, utilisé comme code de valeur manquante.
NUMERIC_RANGES: dict[str, tuple[float | None, float | None]] = {
    "income": (0.0, 1.0),
    "name_email_similarity": (0.0, 1.0),
    "prev_address_months_count": (-1, None),
    "current_address_months_count": (-1, None),
    "customer_age": (0, 120),
    "days_since_request": (0, None),
    "intended_balcon_amount": (None, None),
    "zip_count_4w": (0, None),
    "velocity_6h": (None, None),
    "velocity_24h": (0, None),
    "velocity_4w": (0, None),
    "bank_branch_count_8w": (0, None),
    "date_of_birth_distinct_emails_4w": (0, None),
    "credit_risk_score": (None, None),
    "email_is_free": (0, 1),
    "phone_home_valid": (0, 1),
    "phone_mobile_valid": (0, 1),
    "bank_months_count": (-1, None),
    "has_other_cards": (0, 1),
    "proposed_credit_limit": (0, None),
    "foreign_request": (0, 1),
    "session_length_in_minutes": (-1, None),
    "keep_alive_session": (0, 1),
    "device_distinct_emails_8w": (-1, None),
    "device_fraud_count": (0, None),
}

FEATURE_COLUMNS: list[str] = list(NUMERIC_RANGES) + list(CATEGORIES)
ALL_COLUMNS: list[str] = [TARGET, TIME_COL, *FEATURE_COLUMNS]
