"""Envoie de vraies demandes du jeu de test à l'API, pour alimenter Grafana et le journal.

Usage (l'API doit être lancée) :
    python -m fraud_detection.monitoring.simulate --rows 2000
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

import pandas as pd

from fraud_detection.config import load_params, resolve


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=20, help="demandes par requête")
    parser.add_argument("--pause", type=float, default=1.0, help="secondes entre deux requêtes")
    args = parser.parse_args()

    data = load_params()["data"]
    df = pd.read_parquet(resolve(data["processed_dir"]) / "test.parquet")
    df = df.drop(columns=[data["target"], data["time_col"]]).sample(args.rows, random_state=0)

    review = 0
    for start in range(0, len(df), args.batch):
        applications = df.iloc[start : start + args.batch].to_dict(orient="records")
        request = urllib.request.Request(
            f"{args.url}/predict/batch",
            json.dumps({"applications": applications}).encode(),
            {"Content-Type": "application/json"},
        )
        # L'adresse vient de la ligne de commande, pas d'un tiers
        with urllib.request.urlopen(request) as response:  # nosec B310
            predictions = json.load(response)["predictions"]
        review += sum(p["decision"] == "review" for p in predictions)
        time.sleep(args.pause)
    print(f"{len(df)} demandes envoyées, {review} à vérifier ({review / len(df):.1%})")


if __name__ == "__main__":
    main()
