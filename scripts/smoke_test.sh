#!/usr/bin/env bash
# Démarre l'image de l'API et vérifie qu'elle répond vraiment, avant de la publier.
# Usage : bash scripts/smoke_test.sh <image>
# MODEL_SIGNING_KEY doit contenir la clé de signature du modèle.
set -euo pipefail

image="$1"
container="$(docker run --detach --env MODEL_SIGNING_KEY "$image")"
trap 'docker rm --force "$container" > /dev/null' EXIT

# Les requêtes partent de l'intérieur du conteneur : aucun port à ouvrir
if ! docker exec --interactive "$container" python - <<'PYTHON'
import json
import time
import urllib.error
import urllib.request

from fraud_detection.data.synthetic import make_synthetic

URL = "http://127.0.0.1:8000"


def call(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(URL + path, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


for _ in range(60):
    try:
        health = call("/health")
        break
    except (urllib.error.URLError, ConnectionError):
        time.sleep(1)
else:
    raise SystemExit("L'API ne répond pas après 60 secondes")
assert health["model_loaded"], health

info = call("/model-info")
applications = make_synthetic(5, seed=1).drop(columns=["fraud_bool", "month"]).to_dict("records")
batch = call("/predict/batch", {"applications": applications})
assert batch["total"] == 5
for prediction in batch["predictions"]:
    assert 0 <= prediction["fraud_score"] <= 1
    expected = "review" if prediction["fraud_score"] >= info["threshold"] else "accept"
    assert prediction["decision"] == expected
print(f"OK : modèle {info['model_version']}, seuil {info['threshold']:.4f}, 5 demandes évaluées")
PYTHON
then
  echo "Échec du test. Journal du conteneur :" >&2
  docker logs "$container" >&2
  exit 1
fi
