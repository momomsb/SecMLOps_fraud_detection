# Détection de fraude à l'ouverture de compte

Projet du module MLOps : un modèle qui détecte les demandes d'ouverture de compte bancaire
frauduleuses, et la chaîne MLOps qui l'entoure.

## Données : Bank Account Fraud (BAF), Feedzai, NeurIPS 2022

- 1 million de demandes réparties sur 8 mois (colonne `month`, de 0 à 7) ;
- 30 variables anonymisées et bruitées (revenu, âge, ancienneté, vélocité des demandes, appareil, etc.) ;
- cible `fraud_bool`, environ 1,1 % de fraude : classes très déséquilibrées ;
- valeurs manquantes codées par des nombres négatifs (`-1`), jamais par NaN.

Source : [Kaggle, sgpjesus/bank-account-fraud-dataset-neurips-2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), fichier `Base.csv`.

**Contrôle** (`data/validate.py`) : colonnes, types, bornes, mois présents, taux de fraude. Une
erreur arrête le pipeline ; une catégorie inconnue donne un simple avertissement. Le bilan est écrit
dans `reports/data_validation.json`.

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
pip install -r requirements-dev.txt
pip install -e .
```

Vérifier le code avant chaque commit :

```powershell
pytest -q
ruff check src tests
```

## Structure

```
├── data/raw/                 Base.csv (suivi par DVC)
├── data/processed/           train, valid, test en parquet (sorties DVC)
├── models/                   modèle et métadonnées (sorties DVC)
├── reports/                  rapports et métriques, suivis par git
├── src/fraud_detection/      code du projet
├── tests/                    tests unitaires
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
