from dvc.repo import Repo

from fraud_detection.config import PROJECT_ROOT


def test_dvc_tracks_data_and_model():
    """Une règle .gitignore trop large (`/data/raw/*`) cache Base.csv.dvc à DVC, sans erreur :
    `dvc push` et `dvc pull` oublient alors le dataset."""
    with Repo(PROJECT_ROOT) as repo:
        tracked = {repo.fs.relpath(out.fs_path, repo.root_dir) for out in repo.index.outs}
    tracked = {path.replace("\\", "/") for path in tracked}
    assert {"data/raw/Base.csv", "data/processed", "models/model.joblib"} <= tracked
