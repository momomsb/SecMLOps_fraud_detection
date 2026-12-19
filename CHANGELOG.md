# Journal des versions

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/), versions selon
[SemVer](https://semver.org/lang/fr/).

## [0.1.0] - 2026-12-19

Première version complète de la chaîne MLOps.

### Ajouté

- **Données** : contrôle de `Base.csv` (1 million de demandes) et découpage par mois (0 à 4 pour
  l'entraînement, 5 pour la validation, 6 et 7 pour le test).
- **DVC** : données et modèle versionnés sur Backblaze B2, pipeline `dvc repro`.
- **Modèle** : LightGBM, avec un seuil de décision fixé à 5 % de faux positifs sur le mois 5.
- **Évaluation** : performance sur les mois 6 et 7, mois par mois, et équité selon l'âge.
- **MLflow** : suivi des entraînements et registre de modèles (`candidate`, `champion`).
- **API** : prédictions à l'unité ou par lot de 1000 demandes au plus, métriques Prometheus.
- **Docker** : API, MLflow, Prometheus et Grafana avec `docker compose`.
- **Monitoring** : tableau de bord Grafana et détection de dérive par le PSI.
- **CI** : lint, tests, API avec le vrai modèle et contrôle de `dvc.lock`.
- **CD** : à chaque version, image de l'API testée puis publiée sur `ghcr.io`.

### Résultats sur les mois 6 et 7

- ROC AUC de 0,891 ; 56,4 % des fraudes détectées pour 5,7 % de faux positifs.

### Limites connues

- Les clients légitimes de 50 ans et plus sont signalés à tort environ 3 fois plus souvent que les
  autres (13,2 % contre 4,2 %).
- Six variables ont dérivé entre l'entraînement et le test, sans effet visible sur le score.
- L'API et MLflow n'ont pas d'authentification : à réserver à un usage local. Les contrôles de
  sécurité sont prévus pour la version 0.2.0.
