"""Étape DVC `split` : découpage temporel train / valid / test selon la colonne `month`.

Un découpage aléatoire surestimerait les performances : en production, le modèle
prédit toujours des demandes futures, dont la distribution évolue.
"""

from __future__ import annotations

import pandas as pd

from fraud_detection.config import load_params, resolve

SPLITS = ("train", "valid", "test")


def check_split(split_params: dict) -> None:
    """Refuse un découpage vide, qui se chevauche ou qui n'est pas dans l'ordre du temps."""
    months = {name: split_params[f"{name}_months"] for name in SPLITS}
    for name, values in months.items():
        if not values:
            raise ValueError(f"split.{name}_months est vide")
    for before, after in (("train", "valid"), ("valid", "test")):
        if max(months[before]) >= min(months[after]):
            raise ValueError(
                f"Fuite temporelle : les mois de {before} {months[before]} doivent tous "
                f"précéder ceux de {after} {months[after]}"
            )


def temporal_split(
    df: pd.DataFrame, split_params: dict, time_col: str = "month"
) -> dict[str, pd.DataFrame]:
    check_split(split_params)
    parts = {}
    for name in SPLITS:
        months = split_params[f"{name}_months"]
        absent = sorted(set(months) - set(df[time_col].unique().tolist()))
        if absent:
            raise ValueError(f"split.{name}_months : mois absents des données : {absent}")
        parts[name] = df[df[time_col].isin(months)].reset_index(drop=True)
    return parts


def main() -> None:
    params = load_params()
    data = params["data"]
    df = pd.read_csv(resolve(data["raw_path"]))
    out_dir = resolve(data["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, part in temporal_split(df, params["split"], data["time_col"]).items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        print(f"{name:5s} : {len(part):>7} lignes, fraude {part[data['target']].mean():.3%}")


if __name__ == "__main__":
    main()
