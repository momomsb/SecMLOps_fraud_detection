# Détection de fraude à l'ouverture de compte

Projet du module MLOps : un modèle qui détecte les demandes d'ouverture de compte bancaire
frauduleuses, et la chaîne MLOps qui l'entoure.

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
