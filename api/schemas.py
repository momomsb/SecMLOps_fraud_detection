
"""Schémas Pydantic pour les requêtes et réponses de l'API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fraud_detection.schema import CATEGORIES, NUMERIC_RANGES


class ApplicationInput(BaseModel):
    """Données d'une demande d'ouverture de compte."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    income: float
    name_email_similarity: float
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: float
    intended_balcon_amount: float
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    credit_risk_score: float
    email_is_free: int
    phone_home_valid: int
    phone_mobile_valid: int
    bank_months_count: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    session_length_in_minutes: float
    keep_alive_session: int
    device_distinct_emails_8w: int
    device_fraud_count: int

    payment_type: str
    employment_status: str
    housing_status: str
    source: str
    device_os: str

    @field_validator(*NUMERIC_RANGES.keys())
    @classmethod
    def validate_numeric_ranges(cls, value, info):
        minimum, maximum = NUMERIC_RANGES[info.field_name]

        if minimum is not None and value < minimum:
            raise ValueError(
                f"{info.field_name} doit être supérieur ou égal à {minimum}"
            )

        if maximum is not None and value > maximum:
            raise ValueError(
                f"{info.field_name} doit être inférieur ou égal à {maximum}"
            )

        return value

    @field_validator(*CATEGORIES.keys())
    @classmethod
    def validate_categories(cls, value: str, info):
        allowed = CATEGORIES[info.field_name]

        if value not in allowed:
            raise ValueError(
                f"Valeur invalide pour {info.field_name}. "
                f"Valeurs autorisées : {allowed}"
            )

        return value


class BatchPredictionRequest(BaseModel):
    """Liste de demandes à évaluer en une seule requête."""

    applications: list[ApplicationInput] = Field(min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    """Résultat d'une prédiction."""

    fraud_score: float
    threshold: float
    decision: Literal["accept", "review"]
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Résultats d'une prédiction en lot."""

    predictions: list[PredictionResponse]
    total: int


class ModelInfoResponse(BaseModel):
    """Informations sur le modèle chargé."""

    model_version: str
    threshold: float
    input_features: list[str]
    metrics: dict[str, float]
