# Détection de fraude à l'ouverture de compte

[![CI](https://github.com/momomsb/SecMLOps_fraud_detection/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/momomsb/SecMLOps_fraud_detection/actions/workflows/ci.yml)
[![Sécurité](https://github.com/momomsb/SecMLOps_fraud_detection/actions/workflows/security.yml/badge.svg?branch=develop)](https://github.com/momomsb/SecMLOps_fraud_detection/actions/workflows/security.yml)
[![Version](https://img.shields.io/github/v/release/momomsb/SecMLOps_fraud_detection)](https://github.com/momomsb/SecMLOps_fraud_detection/releases)

Un modèle qui repère les demandes d'ouverture de compte bancaire frauduleuses, et toute la chaîne
MLOps qui l'entoure : données versionnées, pipeline reproductible, suivi des expériences, API,
conteneurs, surveillance, sécurité, intégration et livraison continues. Projet du module MLOps.

## Résultats

Le modèle est évalué sur les deux derniers mois de données (205 011 demandes), jamais utilisés pour
l'entraînement ni pour les réglages.

| Mesure | Valeur | Lecture |
|---|---|---|
| Fraudes détectées | **56,4 %** | 1 623 fraudes sur 2 878 |
| Clients légitimes signalés à tort | **5,7 %** | objectif : 5 % |
| ROC AUC | 0,891 | 0,5 pour un modèle au hasard |
| PR AUC | 0,183 | 0,014 pour un modèle au hasard |

Une demande signalée n'est pas refusée : elle est envoyée en vérification. Environ une sur huit est
réellement une fraude, alors que la fraude ne représente que 1,4 % des demandes.

## Essayer l'API

Avec Docker, sans rien installer d'autre (la 0.1.0 est la dernière version qui démarre sans la clé de
signature du groupe) :

```powershell
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/momomsb/secmlops_fraud_detection:0.1.0
```

La documentation interactive est sur http://localhost:8000/docs. Dans `POST /predict`, cliquer sur
**Try it out** et coller cette demande :

<details>
<summary>Exemple de demande (données fictives)</summary>

```json
{
  "income": 0.9,
  "name_email_similarity": 0.15,
  "prev_address_months_count": -1,
  "current_address_months_count": 180,
  "customer_age": 50,
  "days_since_request": 0.02,
  "intended_balcon_amount": -1.0,
  "zip_count_4w": 1200,
  "velocity_6h": 5200.0,
  "velocity_24h": 4700.0,
  "velocity_4w": 4300.0,
  "bank_branch_count_8w": 5,
  "date_of_birth_distinct_emails_4w": 4,
  "credit_risk_score": 230,
  "email_is_free": 1,
  "phone_home_valid": 0,
  "phone_mobile_valid": 1,
  "bank_months_count": -1,
  "has_other_cards": 0,
  "proposed_credit_limit": 1500,
  "foreign_request": 0,
  "session_length_in_minutes": 6.5,
  "keep_alive_session": 0,
  "device_distinct_emails_8w": 1,
  "device_fraud_count": 0,
  "payment_type": "AC",
  "employment_status": "CA",
  "housing_status": "BA",
  "source": "INTERNET",
  "device_os": "windows"
}
```

</details>

Réponse :

```json
{
  "fraud_score": 0.7661719798107441,
  "threshold": 0.2233889225000558,
  "decision": "review",
  "model_version": "380a89423d7a"
}
```

## Architecture

```mermaid
flowchart LR
    B2[("Backblaze B2<br/>données et modèle")]
    subgraph DVC["Pipeline DVC"]
        direction LR
        V[validate] --> S[split] --> T[train] --> E[evaluate] --> R[register]
        S --> D[drift]
        T --> D
    end
    B2 <-->|dvc pull, dvc push| DVC
    R --> M[("MLflow")]
    T -->|modèle et seuil| API["API FastAPI"]
    API -->|métriques| P[Prometheus] --> G[Grafana]
    API -.->|journal, si activé| D
    CI["CI : chaque pull request"] -->|teste| DVC
    CD["CD : chaque version"] -->|publie l'image| API
```

| Besoin | Outil | Où |
|---|---|---|
| Code et collaboration | Git, GitHub, GitFlow | |
| Données, modèle et pipeline | DVC, Backblaze B2 | `dvc.yaml`, `params.yaml` |
| Modèle | scikit-learn, LightGBM | `src/fraud_detection/` |
| Suivi des expériences | MLflow | `src/fraud_detection/register.py` |
| API | FastAPI | `api/` |
| Conteneurs | Docker, docker compose | `Dockerfile*`, `docker-compose*.yml` |
| Surveillance | Prometheus, Grafana, PSI | `configs/`, `src/fraud_detection/monitoring/` |
| Sécurité | HMAC, Gitleaks, CodeQL, Trivy, bandit, pip-audit | `src/fraud_detection/security.py`, `.github/workflows/security.yml` |
| Intégration et livraison continues | GitHub Actions, ghcr.io | `.github/workflows/` |

## Installation

Il faut Python 3.12 ou plus récent, et Docker pour la pile complète.

```powershell
git clone https://github.com/momomsb/SecMLOps_fraud_detection.git
cd SecMLOps_fraud_detection
python -m venv .venv
.venv\Scripts\activate          # Linux et macOS : source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-api.txt
pip install -e .
```

Récupérer ensuite les données et le modèle, de l'une de ces deux façons.

**Membres du groupe**, avec une clé du stockage partagé, saisie une seule fois :

```powershell
dvc remote modify --local storage access_key_id <keyID>
dvc remote modify --local storage secret_access_key <applicationKey>
dvc pull
```

L'option `--local` est indispensable : sans elle, la clé partirait sur GitHub.

Le modèle partagé est signé. Demander aussi au groupe la clé de signature, la garder hors du dépôt et
l'indiquer dans chaque nouveau terminal :

```powershell
$env:MODEL_SIGNING_KEY_FILE="C:\chemin\hors-du-depot\model-signing.key"
```

**Sans clé** : télécharger `Base.csv` depuis
[Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), le placer
dans `data/raw/`, puis lancer `dvc repro`, qui recrée le reste. Le modèle obtenu n'est pas signé : pour
Docker, créer d'abord [sa propre clé](#signer-le-modèle).

## Lancer la pile complète

L'API en conteneur refuse un modèle non signé : `MODEL_SIGNING_KEY_FILE` doit être défini.

```powershell
docker compose up -d --build
```

| Service | Adresse | |
|---|---|---|
| API | http://localhost:8000/docs | |
| MLflow | http://localhost:5000 | vide au premier démarrage |
| Prometheus | http://localhost:9090 | |
| Grafana | http://localhost:3000 | `admin` / `admin`, à changer avec `GRAFANA_ADMIN_PASSWORD` |

Pour alimenter Grafana avec de vraies demandes du jeu de test (environ deux minutes), puis
enregistrer le modèle sur le serveur MLflow :

```powershell
python -m fraud_detection.monitoring.simulate --rows 2000

$env:MLFLOW_TRACKING_URI="http://localhost:5000"
python -m fraud_detection.register
Remove-Item Env:MLFLOW_TRACKING_URI     # revenir à la base locale
```

L'image de l'API contient le modèle présent dans `models/` au moment de la construction : relancer la
commande avec `--build` après un changement de modèle. `docker compose down` arrête tout.

Depuis la version 0.2.0, MLflow ne tourne plus en root. Un volume créé avant doit changer de
propriétaire, une seule fois et conteneurs arrêtés (`projet_` est le nom du dossier) :

```powershell
docker run --rm -v projet_mlflow-data:/mlflow python:3.12-slim chown -R 10001:10001 /mlflow
```

## Données

Le projet utilise le fichier `Base.csv` du jeu Bank Account Fraud (BAF), publié par Feedzai à NeurIPS
2022 : 1 million de demandes sur 8 mois, 30 variables anonymisées et environ 1,1 % de fraude. Les
valeurs manquantes y sont codées par des nombres négatifs.

**Contrôle.** L'étape `validate` vérifie l'empreinte du fichier, les colonnes, les catégories, les
bornes, les mois présents et le taux de fraude. Une erreur arrête le pipeline, de même qu'une colonne
ou une catégorie inconnue.

**Découpage par mois.** En production, un modèle juge toujours des demandes futures. Un découpage au
hasard mélangerait passé et futur, et surestimerait les performances.

| Jeu | Mois | Usage |
|---|---|---|
| Entraînement | 0 à 4 | apprendre |
| Validation | 5 | arrêter l'entraînement au bon moment et choisir le seuil |
| Test | 6 et 7 | mesurer le résultat final |

## Modèle

**Préparation.** Les valeurs négatives qui signifient « manquant » deviennent des NaN, que LightGBM
gère directement, et les catégories sont encodées en one-hot. Cette préparation est sauvegardée avec
le modèle : l'API applique donc exactement la même.

**Entraînement.** LightGBM donne dix fois plus de poids aux fraudes, qui sont rares
(`scale_pos_weight`). L'entraînement s'arrête quand l'AUC ne progresse plus sur le mois 5.

**Seuil de décision : 0,2234.** C'est le plus bas qui garde au plus 5 % de faux positifs sur le mois
5. Cette limite est un choix métier : la banque accepte de vérifier au plus 5 % de ses clients
légitimes. Le seuil n'est jamais recalculé sur le test.

| Période | ROC AUC | PR AUC | Fraudes détectées | Faux positifs |
|---|---|---|---|---|
| Validation, mois 5 | 0,896 | 0,181 | 52,6 % | 5,0 % |
| Test, mois 6 | 0,889 | 0,167 | 56,3 % | 6,3 % |
| Test, mois 7 | 0,895 | 0,205 | 56,4 % | 5,0 % |

**Équité.** Au même seuil, les clients légitimes de 50 ans et plus sont signalés à tort environ trois
fois plus souvent que les autres.

| Âge | Faux positifs | Fraudes détectées |
|---|---|---|
| Moins de 50 ans | 4,2 % | 49,2 % |
| 50 ans et plus | 13,2 % | 70,2 % |

## Pipeline et expériences

```powershell
dvc repro            # relance seulement les étapes dont une dépendance a changé
dvc metrics show     # métriques de validation et de test
dvc metrics diff     # écart avec le dernier commit
dvc plots show       # courbes ROC et précision-rappel
```

| Étape | Rôle | Sortie principale |
|---|---|---|
| `validate` | contrôler les données | `reports/data_validation.json` |
| `split` | découper par mois | `data/processed/` |
| `train` | entraîner et fixer le seuil | `models/`, `reports/train_metrics.json` |
| `evaluate` | mesurer sur le test, par mois et par âge | `reports/eval_metrics.json`, `reports/fairness.json`, `reports/drift.json` |
| `register` | enregistrer dans MLflow | `reports/mlflow_run.json` (local) |
| `drift` | mesurer la dérive | `reports/drift_report.html` |

**Essayer un réglage** : modifier `params.yaml`, lancer `dvc repro`, puis comparer. Pour garder le
résultat, commiter `params.yaml`, `dvc.lock` et `reports/`, puis lancer `dvc push`. Pour revenir à une
ancienne version, `git switch` ou `git checkout <commit>`, puis `dvc checkout`.

**MLflow** garde chaque entraînement : paramètres, métriques, rapports et modèle. Dans son registre,
`candidate` désigne la dernière version et `champion` celle de production. Une version ne devient
`champion` que si, sur le test, elle a au plus 6 % de faux positifs, une ROC AUC d'au moins 0,85, un
écart de faux positifs entre groupes d'âge inférieur à 4 fois (ratio d'au moins 0,25), et fait au moins
aussi bien que le champion actuel.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db     # puis http://localhost:5000
```

## API

| Méthode | Route | Rôle |
|---|---|---|
| POST | `/predict` | score d'une demande, et décision `accept` ou `review` |
| POST | `/predict/batch` | même chose pour 1 à 1000 demandes |
| GET | `/model-info` | version, seuil, variables et métriques du modèle |
| GET | `/health` | état de l'API |
| GET | `/metrics` | métriques pour Prometheus |

Une valeur hors bornes ou une catégorie inconnue est refusée (code 422). Au-delà de 120 requêtes de
prédiction par minute et par adresse IP, l'API répond 429 (réglage : `API_RATE_LIMIT_PER_MINUTE`).

Chaque prédiction est ajoutée à `logs/predictions.jsonl`, jamais commité : date, identifiant de
requête, version du modèle et décision. Les variables du client et le score n'y figurent que si
`API_LOG_FEATURES=true`.

Pour la lancer sans Docker : `uvicorn api.main:app --reload`.

## Surveillance

**Le service.** Le tableau de bord Grafana « API fraude » montre l'état de l'API, le nombre de
demandes, la part à vérifier, les scores et la durée des prédictions.

**Les données.** Le PSI (Population Stability Index) compare la distribution de chaque variable à
celle de l'entraînement : moins de 0,1 stable, de 0,1 à 0,25 à surveiller, au-delà dérive.

```powershell
python -m fraud_detection.monitoring.drift                # entraînement contre test
python -m fraud_detection.monitoring.drift --production   # entraînement contre demandes de l'API
```

La seconde commande a besoin des variables des demandes : lancer l'API avec
`$env:API_LOG_FEATURES="true"`.

Avec `--fail-on-alert`, la commande renvoie le code 1 en cas de dérive. Elle ne le fait pas sous 500
demandes, car le résultat n'est alors pas fiable.

Entre l'entraînement et le test, six variables ont dérivé, mais le score du modèle est resté stable
(PSI de 0,006), tout comme la ROC AUC. Une dérive indique donc où regarder ; elle n'impose pas à elle
seule de réentraîner.

| Variable | PSI |
|---|---|
| `velocity_4w` | 3,74 |
| `velocity_24h` | 1,89 |
| `velocity_6h` | 1,09 |
| `zip_count_4w` | 0,49 |
| `date_of_birth_distinct_emails_4w` | 0,40 |
| `credit_risk_score` | 0,26 |

## Sécurité

| Élément | Protection |
|---|---|
| Données | empreinte comparée à celle de DVC, colonnes personnelles refusées |
| Modèle | empreinte SHA-256 et signature HMAC vérifiées avant chaque chargement |
| API | limite de débit, identifiant de requête, journal minimal et limité en taille |
| Conteneurs | API et MLflow sans root, en lecture seule, ports ouverts à la machine locale uniquement |
| Code et dépendances | Gitleaks, CodeQL, Trivy, `bandit`, `pip-audit` et Dependabot |

### Signer le modèle

La même clé, d'au moins 32 octets, sert à signer et à vérifier. Le groupe en partage une seule, gardée
hors du dépôt. Pour en créer une :

```powershell
python -c "import secrets, sys; open(sys.argv[1], 'x').write(secrets.token_hex(32))" C:\chemin\hors-du-depot\model-signing.key
```

Puis signer, dans le même terminal :

```powershell
$env:MODEL_SIGNING_KEY_FILE="C:\chemin\hors-du-depot\model-signing.key"
$env:MODEL_REQUIRE_SIGNATURE="true"
dvc repro --force
```

DVC ne suit pas la clé : `--force` est nécessaire à la première signature et à chaque changement de
clé. Il faut alors mettre à jour le secret GitHub `MODEL_SIGNING_KEY`, sinon la CI échoue.

En local, `MODEL_REQUIRE_SIGNATURE` vaut `false` par défaut : un modèle non signé est accepté, mais un
modèle signé exige toujours la clé.

## Intégration et livraison continues

**CI**, à chaque pull request et à chaque fusion dans `develop` ou `main` :

1. `ruff`, `bandit`, `pip-audit` et `pytest` sur des données synthétiques ;
2. récupération du vrai modèle, scan des images Docker, tests de l'API (après fusion seulement), puis
   contrôle que `dvc.lock` est à jour.

`security.yml` y ajoute Gitleaks, CodeQL et Trivy, aussi lancés chaque semaine.

Les données sont gardées en cache sur GitHub. Une erreur 403 à leur récupération indique en général
que le quota quotidien de téléchargement de Backblaze est dépassé. Les clés sont dans les secrets
GitHub `B2_KEY_ID`, `B2_APP_KEY` et `MODEL_SIGNING_KEY`.

**CD**, à chaque tag `vX.Y.Z` posé sur `main` :

1. contrôle du tag et de la version ;
2. construction de l'image de l'API avec le modèle de ce commit ;
3. démarrage du conteneur et envoi de demandes de test ;
4. publication sur `ghcr.io/momomsb/secmlops_fraud_detection` ;
5. création de la release GitHub avec les rapports du modèle.

Un échec annule la suite. Pour déployer la version publiée depuis un clone du dépôt, sans Python ni
DVC, mais avec `MODEL_SIGNING_KEY_FILE` défini :

```powershell
$env:API_VERSION="0.2.0"     # facultatif : la dernière version par défaut
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

## Contribuer

Le groupe suit GitFlow.

| Branche | Rôle | Créée depuis | Fusionnée dans |
|---|---|---|---|
| `main` | versions livrées, chacune avec son tag | | |
| `develop` | fonctionnalités terminées | `main` | |
| `feature/<nom>`, `bugfix/<nom>` | une fonctionnalité ou une correction | `develop` | `develop` |
| `release/<version>` | préparation d'une version | `develop` | `main` et `develop` |
| `hotfix/<version>` | correctif urgent | `main` | `main` et `develop` |

```powershell
git switch develop
git pull
git switch -c feature/ma-fonctionnalite
# modifications, puis avant chaque commit :
pytest -q
ruff check src tests api
```

- Toute modification passe par une pull request, avec une CI verte, fusionnée par **Create a merge
  commit**.
- Les messages suivent les [Conventional Commits](https://www.conventionalcommits.org/fr/) : `feat:`,
  `fix:`, `test:`, `docs:`, `ci:`, `chore:`.

**Livrer une version** : préparer `release/X.Y.Z` avec le numéro dans `pyproject.toml` et
`src/fraud_detection/__init__.py`, et le [journal des versions](CHANGELOG.md). La fusionner dans
`main`, puis :

```powershell
git switch main
git pull
git tag -a vX.Y.Z -m "Version X.Y.Z"
git push origin vX.Y.Z
```

Fusionner enfin la même branche dans `develop`.

## Organisation du dépôt

```
├── src/fraud_detection/
│   ├── data/                 contrôle, découpage, données synthétiques
│   ├── monitoring/           dérive et simulation de trafic
│   ├── features.py           préparation des variables
│   ├── train.py              entraînement et seuil
│   ├── evaluate.py           évaluation et équité
│   ├── security.py           empreinte et signature du modèle
│   ├── drift.py              dérive calculée pendant l'évaluation
│   └── register.py           MLflow
├── api/                      API FastAPI
├── tests/                    tests
├── scripts/                  test de l'image Docker avant publication
├── configs/                  Prometheus et Grafana
├── data/, models/            fichiers suivis par DVC
├── reports/                  métriques et rapports
├── .github/workflows/        CI, CD et contrôles de sécurité
├── dvc.yaml, dvc.lock        pipeline et empreintes
└── params.yaml               tous les réglages
```

## Limites et suite

- **Équité** : l'écart de faux positifs selon l'âge est mesuré, mais pas corrigé. Pistes : un seuil
  par groupe, ou un modèle sans la variable d'âge.
- **Seuil** : fixé sur le mois 5, il dépasse la limite de 5 % au mois 6. Il faudrait le réajuster
  régulièrement.
- **Sécurité** : l'API et MLflow n'ont pas d'authentification, et sont donc réservés à un usage local.
  Un déploiement public demanderait aussi HTTPS et une limite de débit partagée entre serveurs.
- **Signature** : la clé qui vérifie le modèle permet aussi de le signer. Une signature asymétrique
  éviterait de partager ce secret avec chaque utilisateur de l'image.
- **Déploiement** : l'image est publiée automatiquement, mais son installation sur un serveur reste
  manuelle.
