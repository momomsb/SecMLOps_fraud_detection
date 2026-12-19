# Détection de fraude à l'ouverture de compte

Projet du module MLOps : un modèle qui détecte les demandes d'ouverture de compte bancaire
frauduleuses, et la chaîne MLOps qui l'entoure.

[![CI](https://github.com/momomsb/SecMLOps_fraud_detection/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/momomsb/SecMLOps_fraud_detection/actions/workflows/ci.yml)

## Données : Bank Account Fraud (BAF), Feedzai, NeurIPS 2022

- 1 million de demandes réparties sur 8 mois (colonne `month`, de 0 à 7) ;
- 30 variables anonymisées et bruitées (revenu, âge, ancienneté, vélocité des demandes, appareil, etc.) ;
- cible `fraud_bool`, environ 1,1 % de fraude : classes très déséquilibrées ;
- valeurs manquantes codées par des nombres négatifs (`-1`), jamais par NaN.

Source : [Kaggle, sgpjesus/bank-account-fraud-dataset-neurips-2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), fichier `Base.csv`.

**Contrôle** (`data/validate.py`) : colonnes, types, bornes, mois présents, taux de fraude et
intégrité du fichier. Les colonnes ou catégories inconnues arrêtent le pipeline ; les colonnes PII
inattendues sont refusées. Le bilan est écrit dans `reports/data_validation.json` sans recopier les
valeurs de catégories inconnues.

**Découpage par mois** (`data/split.py`) : un découpage aléatoire surestimerait les performances,
puisqu'en production on prédit toujours le futur.

| Jeu | Mois | Usage |
|---|---|---|
| train | 0 à 4 | entraînement |
| valid | 5 | early stopping et choix du seuil |
| test | 6 et 7 | évaluation finale, jamais utilisé avant |

Le code refuse un découpage où ces périodes se chevauchent ou ne se suivent pas dans le temps.

## Installation

Python 3.12 ou plus récent.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt -r requirements-api.txt
pip install -e .
```

Vérifier le code avant chaque commit :

```powershell
pytest -q
ruff check src tests api
```

## Pipeline DVC

Git suit le code et de petits fichiers d'empreintes (`Base.csv.dvc`, `dvc.lock`). DVC garde les
données et les modèles correspondants dans son cache et sur un stockage partagé.

```powershell
dvc pull          # récupère données et modèles (clé nécessaire, voir plus bas)
dvc repro         # relance uniquement les étapes dont une dépendance a changé
dvc dag           # affiche le graphe des étapes
```

Après un `dvc repro` qui a changé des résultats, il faut commiter `dvc.lock` et `reports/` avec le
code, puis faire `dvc push`. Pour revenir à une ancienne version : `git switch` ou
`git checkout <commit>`, puis `dvc checkout`.

**Accéder au stockage partagé** : un bucket privé Backblaze B2, déjà déclaré dans `.dvc/config`.
Chacun saisit une seule fois sa propre clé :

```powershell
# --local écrit les clés dans .dvc/config.local, qui n'est jamais commité
dvc remote modify --local storage access_key_id <keyID>
dvc remote modify --local storage secret_access_key <applicationKey>
dvc pull
```

Ne jamais oublier `--local` : sans cette option, la clé partirait sur GitHub.

Sans clé, il suffit de placer `Base.csv` dans `data/raw/`, puis de lancer `dvc repro`.

**Ajouter une étape** (évaluation, dérive, etc.) : ajouter un bloc dans `dvc.yaml` avec sa commande
(`cmd`), ses entrées (`deps`, `params`) et ses sorties (`outs`, `metrics`), puis lancer `dvc repro`.

## Modèle

- **Variables** (`features.py`) : les valeurs négatives des colonnes concernées deviennent des NaN,
  que LightGBM gère nativement ; les catégories sont encodées en one-hot ; `month` et
  `device_fraud_count` (constante) sont exclues. Ce prétraitement est sauvegardé avec le modèle :
  l'API n'a rien à refaire.
- **LightGBM** (`train.py`) : `scale_pos_weight` compense le déséquilibre des classes, et l'early
  stopping suit l'AUC sur le mois 5.
- **Seuil de décision** : le plus bas qui garde au plus 5 % de faux positifs sur le mois 5. La
  contrainte est métier : la banque accepte de vérifier au plus 5 % des clients légitimes. Une
  demande est signalée si `score >= seuil`.

Résultats sur la validation (mois 5), dans `reports/train_metrics.json` :

| ROC AUC | PR AUC | Rappel au seuil | FPR au seuil | Seuil |
|---|---|---|---|---|
| 0,896 | 0,181 | 52,6 % | 5,0 % | 0,2234 |

Ces chiffres sont un peu optimistes, puisque le mois 5 sert aussi à l'early stopping et au choix du
seuil. La mesure honnête est celle des mois 6 et 7, dans la section suivante.

**Utiliser le modèle** depuis une autre partie du projet :

```python
import json
import joblib

model = joblib.load("models/model.joblib")
meta = json.load(open("models/metadata.json", encoding="utf-8"))
scores = model.predict_proba(df[meta["input_features"]])[:, 1]
a_verifier = scores >= meta["threshold"]
```

Pour changer un hyperparamètre : modifier `params.yaml`, lancer `dvc repro`, puis comparer avec
`dvc metrics diff`.

## Évaluation

L'étape `evaluate` (`evaluate.py`) mesure le modèle sur les mois 6 et 7, jamais vus à l'entraînement.
Le seuil est lu dans `models/metadata.json` et n'est pas recalculé : on mesure la décision qui serait
réellement appliquée en production.

| Période | ROC AUC | PR AUC | Rappel au seuil | FPR au seuil |
|---|---|---|---|---|
| Mois 6 et 7 | 0,891 | 0,183 | 56,4 % | 5,7 % |
| Mois 6 | 0,889 | 0,167 | 56,3 % | 6,3 % |
| Mois 7 | 0,895 | 0,205 | 56,4 % | 5,0 % |

Le classement reste stable, mais la limite de 5 % de faux positifs, fixée sur le mois 5, est dépassée
au mois 6.

**Équité selon l'âge** (`reports/fairness.json`) : au même seuil, les clients légitimes de 50 ans et
plus sont signalés à tort environ 3 fois plus souvent que les autres.

| Groupe | FPR | Rappel |
|---|---|---|
| Moins de 50 ans | 4,2 % | 49,2 % |
| 50 ans et plus | 13,2 % | 70,2 % |

```powershell
dvc metrics show   # métriques de validation et de test
dvc plots show     # courbes ROC et précision-rappel (page HTML)
```

## Structure

```
├── data/raw/                 Base.csv (suivi par DVC)
├── data/processed/           train, valid, test en parquet (sorties DVC)
├── models/                   modèle et métadonnées (sorties DVC)
├── reports/                  rapports et métriques, suivis par git
├── src/fraud_detection/      code du projet
├── api/                      API FastAPI
├── scripts/                  test de l'image Docker avant publication
├── tests/                    tests unitaires
├── .github/workflows/        CI et release
├── Dockerfile*               images de l'API et de MLflow
├── configs/                  Prometheus et tableau de bord Grafana
├── docker-compose.yml        API, MLflow, Prometheus et Grafana ensemble
├── docker-compose.prod.yml   même chose avec l'image publiée par la CD
├── params.yaml               paramètres du pipeline
└── dvc.yaml / dvc.lock       pipeline et empreintes de la dernière exécution
```

## Organisation du travail : GitFlow

| Branche | Rôle | Créée depuis | Fusionnée dans |
|---|---|---|---|
| `main` | versions livrées, chacune taguée `vX.Y.Z` | | |
| `develop` | intégration des fonctionnalités terminées | `main` | |
| `feature/<nom>` | une fonctionnalité | `develop` | `develop` |
| `release/<version>` | préparation d'une version | `develop` | `main` et `develop` |
| `hotfix/<version>` | correctif urgent | `main` | `main` et `develop` |

Règles du groupe :

- pas de commit direct sur `main` ni sur `develop` ;
- fusion toujours en `--no-ff`, pour que chaque fonctionnalité reste visible dans l'historique ;
- messages au format [Conventional Commits](https://www.conventionalcommits.org/fr/) :
  `feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`.

```powershell
git switch develop
git pull
git switch -c feature/ma-fonctionnalite
# modifications, commits
git push -u origin feature/ma-fonctionnalite
# puis pull request vers develop (et non vers main)
```



## Suivi MLflow et registre de modèles

L'étape `register` enregistre chaque entraînement dans MLflow (paramètres, métriques de validation,
de test et d'équité, rapports, modèle) et ajoute le modèle au registre `baf-fraud-lgbm` :

- `candidate` : la dernière version enregistrée ;
- `champion` : la version de production, mise à jour seulement si FPR test ≤ 0,06,
  ROC AUC test ≥ 0,85, ratio FPR par âge ≥ 0,25 et ROC AUC au moins égale à celle du champion actuel.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db      # puis http://127.0.0.1:5000
```

Charger le modèle de production :

    model = mlflow.sklearn.load_model("models:/baf-fraud-lgbm@champion")

## API

L'API (`api/`) charge le modèle et son seuil au démarrage. Il faut donc avoir fait `dvc pull` ou
`dvc repro` avant.

```powershell
uvicorn api.main:app --reload       # puis http://127.0.0.1:8000/docs
```

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état de l'API et du modèle |
| GET | `/model-info` | version, seuil, variables et métriques du modèle |
| POST | `/predict` | score d'une demande et décision `accept` ou `review` |
| POST | `/predict/batch` | même chose pour 1 à 1000 demandes |
| GET | `/metrics` | métriques au format Prometheus |

Une valeur hors bornes ou une catégorie inconnue est refusée (code 422). Chaque prédiction est
ajoutée à `logs/predictions.jsonl`, jamais commité : date, identifiant de requête, version du modèle
et décision. Les variables du client et le score n'y figurent que si `API_LOG_FEATURES=true`.

## Docker

L'API refuse un modèle non signé : définir d'abord `MODEL_SIGNING_KEY_FILE` (voir
[Signer un modèle](#signer-un-modèle-et-démarrer-docker-compose)).

```powershell
docker compose up -d --build
docker compose down                 # arrêter
```

- API : http://localhost:8000/docs
- MLflow : http://localhost:5000
- Prometheus : http://localhost:9090
- Grafana : http://localhost:3000, utilisateur `admin`, mot de passe `admin` par défaut
  (à changer avec la variable `GRAFANA_ADMIN_PASSWORD`)

L'image de l'API contient le modèle présent dans `models/` au moment de la construction : la
reconstruire après un changement de modèle. Le serveur MLflow démarre vide. Pour y enregistrer le
modèle actuel :

```powershell
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
python -m fraud_detection.register
Remove-Item Env:MLFLOW_TRACKING_URI   # revenir à la base locale
```

## Monitoring

**Le service, en temps réel.** Prometheus relève `/metrics` sur l'API toutes les 15 secondes. Grafana
affiche le tableau de bord « Fraude / API fraude » : état de l'API, nombre de demandes, part à
vérifier, scores et durée des prédictions. Pour l'alimenter avec de vraies demandes du jeu de test :

```powershell
python -m fraud_detection.monitoring.simulate --rows 2000
```

**Les données et le modèle, dans la durée.** `monitoring/drift.py` compare chaque variable, et le
score du modèle, aux mois d'entraînement avec le PSI (Population Stability Index) : moins de 0,1
stable, de 0,1 à 0,25 à surveiller, au-delà dérive.

```powershell
dvc repro                                                # mois 0 à 4 contre mois 6 et 7
python -m fraud_detection.monitoring.drift --production  # contre les demandes reçues par l'API
```

La seconde commande a besoin des variables des demandes : lancer l'API avec `API_LOG_FEATURES=true`.

Les rapports sont dans `reports/drift_report.html` et `reports/drift_production.html` (ce dernier
n'est pas commité). Avec `--fail-on-alert`, la commande renvoie le code 1 en cas de dérive, sauf s'il
y a moins de 500 demandes : le résultat n'est alors pas fiable.

Entre les mois 0 à 4 et les mois 6 et 7, six variables ont dérivé :

| Variable | PSI |
|---|---|
| `velocity_4w` | 3,74 |
| `velocity_24h` | 1,89 |
| `velocity_6h` | 1,09 |
| `zip_count_4w` | 0,49 |
| `date_of_birth_distinct_emails_4w` | 0,40 |
| `credit_risk_score` | 0,26 |

Le score du modèle, lui, est stable (PSI de 0,006), tout comme la ROC AUC (0,896 au mois 5, 0,891 sur
le test). Une dérive des variables ne suffit donc pas à justifier un réentraînement : elle indique où
regarder.

## Intégration continue

À chaque push et pull request vers `develop` ou `main`, `ci.yml` lance deux jobs :

1. **Lint et tests** : `ruff`, `bandit`, `pip-audit` et `pytest` sur des données synthétiques ;
2. **Données DVC et dvc.lock** : `dvc pull`, scan Trivy des images, tests de l'API avec le vrai
   modèle (sauf sur les pull requests), puis vérification que `dvc.lock` est à jour (toutes les
   étapes sauf `register`).

`security.yml` cherche aussi des secrets (Gitleaks) et des failles (CodeQL, Trivy).

Le second job lit les données avec les secrets GitHub `B2_KEY_ID` et `B2_APP_KEY`. Il les garde en
cache sur GitHub et ne télécharge que les fichiers qui ont changé. Une erreur 403 sur `dvc pull`
indique en général que le quota quotidien de téléchargement de Backblaze est dépassé.

## Livraison continue

Un tag `vX.Y.Z` posé sur `main` déclenche `release.yml` :

1. vérifier que le tag est sur `main` et correspond à la version de `pyproject.toml` ;
2. récupérer avec DVC le modèle de ce commit et construire l'image de l'API ;
3. démarrer le conteneur et lui envoyer des demandes (`scripts/smoke_test.sh`) ;
4. publier l'image sur `ghcr.io/momomsb/secmlops_fraud_detection`, avec le numéro de version et
   `latest` ;
5. créer la release GitHub avec les rapports du modèle.

Si une étape échoue, rien n'est publié ensuite.

**Livrer une version**, une fois la branche `release/X.Y.Z` fusionnée dans `main` :

```powershell
git switch main
git pull
git tag -a vX.Y.Z -m "Version X.Y.Z"
git push origin vX.Y.Z
```

**Déployer la version publiée**, depuis un clone du dépôt, avec Docker mais sans Python ni DVC :

```powershell
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

Pour revenir à une version précédente, définir `API_VERSION` (par exemple
`$env:API_VERSION="0.1.0"`), puis relancer la même commande.

## Configuration des protections SecMLOps

Les contrôles suivants sont déjà actifs. Les éléments marqués « à configurer » dépendent des
secrets ou de l'infrastructure de votre environnement.

| Protection | Valeur par défaut / configuration |
|---|---|
| Validation des données | Le schéma, les valeurs, les catégories et l'intégrité DVC sont vérifiés par `validate`. Aucune configuration supplémentaire n'est nécessaire. |
| Signature du modèle | Facultative en exécution locale. Définir `MODEL_SIGNING_KEY_FILE` ou `MODEL_SIGNING_KEY` pour signer le modèle ; la clé doit faire au moins 32 octets et les deux variables ne doivent pas être définies simultanément. |
| Signature obligatoire | `MODEL_REQUIRE_SIGNATURE=false` par défaut en local. Passer à `true` pour refuser les modèles non signés. Docker Compose l'impose déjà. |
| Limitation de débit API | 120 prédictions/minute/IP. Pour un lancement hors Compose, `API_RATE_LIMIT_PER_MINUTE` permet de changer cette valeur. Elle est définie à `120` dans `docker-compose.yml`. |
| Dérive et promotion | Les seuils PSI et d'équité/promotion sont configurables dans `params.yaml` (`evaluation.drift_psi_threshold`, `mlflow.promotion.min_age_fpr_ratio`). |
| Journal de l'API | Sans variables client ni score par défaut. `API_LOG_FEATURES=true` les ajoute, pour mesurer la dérive en production. |
| Accès DVC | Les identifiants B2 doivent rester dans `.dvc/config.local`, configuré avec `dvc remote modify --local` ; ne pas les commiter. |

### Signer un modèle et démarrer Docker Compose

Utilisez un fichier de clé hors du dépôt, contenant la clé partagée par les environnements qui
doivent vérifier le même modèle. Définissez-la avant l'entraînement et conservez-la pour l'API :

```powershell
$env:MODEL_SIGNING_KEY_FILE = "C:\chemin\hors-du-depot\model-signing.key"
$env:MODEL_REQUIRE_SIGNATURE = "true"
dvc repro --force train evaluate register
```

Le secret n'est pas suivi par DVC : après une première signature ou une rotation de clé, le
`--force` est nécessaire pour régénérer le modèle et les étapes aval. Ne créez pas une clé
différente par développeur pour vérifier un artefact partagé.

Compose exige le chemin du fichier secret sur la machine hôte. Dans la même fenêtre PowerShell :

```powershell
if (-not (Test-Path $env:MODEL_SIGNING_KEY_FILE)) {
    throw "Le fichier de clé HMAC est introuvable."
}
docker compose config
docker compose up --build -d
Invoke-RestMethod http://127.0.0.1:8000/health
```

L'erreur « `MODEL_SIGNING_KEY_FILE` is missing » de `docker compose config` signifie que cette
variable n'a pas été définie dans le terminal courant. L'API n'a pas d'authentification ; les ports
Compose sont liés à `127.0.0.1`. En production, configurer HTTPS/proxy et un limiteur distribué.

MLflow ne tourne plus en root. Un volume `mlflow-data` créé avant ce changement doit changer de
propriétaire, une seule fois, conteneurs arrêtés (le préfixe `projet_` est le nom du dossier) :

```powershell
docker run --rm -v projet_mlflow-data:/mlflow python:3.12-slim chown -R 10001:10001 /mlflow
```

### Secrets CI et limites à configurer

Dans les secrets GitHub Actions, définir `B2_KEY_ID` et `B2_APP_KEY` pour l'accès au remote DVC,
ainsi que `MODEL_SIGNING_KEY` avec la même valeur que la clé utilisée pour signer le modèle.
Ne jamais inscrire ces valeurs dans le dépôt ou dans un fichier versionné.

Le chiffrement au repos du bucket doit être activé côté Backblaze. La limitation de l'API est en
mémoire et par processus ; elle ne remplace pas un limiteur distribué. La détection PSI signale un
changement de distribution mais ne constitue pas une détection d'attaque adversariale.
