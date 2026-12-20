import pytest

from fraud_detection.security import (
    load_model_signing_key,
    model_signature,
    sha256_file,
    verify_model_integrity,
)


def test_model_integrity_verifies_hash_and_signature(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"trusted-model")
    digest = sha256_file(model)
    metadata = {
        "model_sha256": digest,
        "model_signature_algorithm": "HMAC-SHA256",
        "model_signature": None,
    }
    signing_key = "test-secret-key-with-at-least-32-bytes"
    metadata["model_signature"] = model_signature(metadata, signing_key)

    assert (
        verify_model_integrity(model, metadata, signing_key, require_signature=True) == digest
    )


def test_model_integrity_rejects_modified_artifact(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"modified-model")

    with pytest.raises(RuntimeError, match="empreinte"):
        verify_model_integrity(model, {"model_sha256": "0" * 64})


def test_model_integrity_requires_signature_when_configured(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"unsigned-model")
    metadata = {"model_sha256": sha256_file(model)}

    with pytest.raises(RuntimeError, match="obligatoire"):
        verify_model_integrity(model, metadata, require_signature=True)


def test_model_integrity_rejects_wrong_signing_key(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"signed-model")
    digest = sha256_file(model)
    metadata = {
        "model_sha256": digest,
        "model_signature_algorithm": "HMAC-SHA256",
        "model_signature": None,
    }
    metadata["model_signature"] = model_signature(
        metadata, "correct-secret-with-at-least-32-bytes"
    )

    with pytest.raises(RuntimeError, match="invalide"):
        verify_model_integrity(
            model, metadata, "wrong-secret-with-at-least-32-bytes", require_signature=True
        )


def test_model_integrity_rejects_modified_metadata(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"signed-model")
    metadata = {
        "model_sha256": sha256_file(model),
        "model_signature_algorithm": "HMAC-SHA256",
        "model_signature": None,
        "threshold": 0.2,
    }
    signing_key = "correct-secret-with-at-least-32-bytes"
    metadata["model_signature"] = model_signature(metadata, signing_key)
    metadata["threshold"] = 0.9

    with pytest.raises(RuntimeError, match="invalide"):
        verify_model_integrity(model, metadata, signing_key, require_signature=True)


def test_load_model_signing_key_from_secret_file(tmp_path, monkeypatch):
    key_file = tmp_path / "model-signing-key"
    key_file.write_text("test-key-from-secret-file\n", encoding="utf-8")
    monkeypatch.setenv("MODEL_SIGNING_KEY_FILE", str(key_file))
    monkeypatch.delenv("MODEL_SIGNING_KEY", raising=False)

    assert load_model_signing_key() == "test-key-from-secret-file"
