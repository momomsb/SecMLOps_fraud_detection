"""Security helpers for model artifact integrity and signing."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_signature(metadata: dict, signing_key: str) -> str:
    if len(signing_key.encode("utf-8")) < 32:
        raise ValueError("MODEL_SIGNING_KEY doit contenir au moins 32 octets.")
    signed_metadata = {
        key: value for key, value in metadata.items() if key != "model_signature"
    }
    payload = json.dumps(
        signed_metadata,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hmac.new(
        signing_key.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def model_signature_required() -> bool:
    value = os.environ.get("MODEL_REQUIRE_SIGNATURE", "false").strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError("MODEL_REQUIRE_SIGNATURE doit valoir true, false, 1 ou 0.")
    return value in {"true", "1"}


def load_model_signing_key() -> str | None:
    key_path = os.environ.get("MODEL_SIGNING_KEY_FILE")
    key = os.environ.get("MODEL_SIGNING_KEY")
    if key_path and key:
        raise RuntimeError("Définir MODEL_SIGNING_KEY_FILE ou MODEL_SIGNING_KEY, pas les deux.")
    if key_path:
        return Path(key_path).read_text(encoding="utf-8").strip()
    return key


def verify_model_integrity(
    model_path: Path,
    metadata: dict,
    signing_key: str | None = None,
    require_signature: bool = False,
) -> str:
    expected_hash = metadata.get("model_sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise RuntimeError("Métadonnées sans empreinte SHA-256 valide du modèle.")

    actual_hash = sha256_file(model_path)
    if not hmac.compare_digest(actual_hash, expected_hash):
        raise RuntimeError("L'empreinte du modèle ne correspond pas aux métadonnées.")

    signature = metadata.get("model_signature")
    if not signature:
        if require_signature:
            raise RuntimeError("Signature du modèle obligatoire mais absente.")
        return actual_hash

    if metadata.get("model_signature_algorithm") != "HMAC-SHA256":
        raise RuntimeError("Algorithme de signature du modèle absent ou non pris en charge.")
    if not signing_key:
        raise RuntimeError("Le modèle est signé, mais MODEL_SIGNING_KEY n'est pas définie.")

    expected_signature = model_signature(metadata, signing_key)
    if not hmac.compare_digest(signature, expected_signature):
        raise RuntimeError("La signature HMAC du modèle est invalide.")
    return actual_hash
