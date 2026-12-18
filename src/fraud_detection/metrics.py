"""Métriques adaptées à la fraude (classe très déséquilibrée, environ 1 %).

L'accuracy n'a pas de sens ici (prédire « jamais fraude » donne 99 %). On suit :
- ROC AUC et PR AUC (average precision) : qualité du classement ;
- TPR à FPR fixé (5 %) : métrique du papier BAF, liée à une contrainte métier
  (la banque accepte de vérifier au plus 5 % des clients légitimes).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def threshold_at_fpr(y_true, scores, target_fpr: float = 0.05) -> float:
    """Seuil le plus bas dont le taux de faux positifs reste <= target_fpr.

    La décision est `score >= seuil`. Si même le score le plus élevé dépasse la cible,
    le seuil est placé juste au-dessus de lui : aucune demande n'est signalée.
    """
    # drop_intermediate=False : roc_curve écarte sinon des seuils candidats
    fpr, _, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    idx = int(np.searchsorted(fpr, target_fpr, side="right") - 1)
    if idx == 0:  # thresholds[0] vaut +inf, que JSON ne sait pas représenter
        return float(np.nextafter(np.max(scores), np.inf))
    return float(thresholds[idx])


def tpr_at_fpr(y_true, scores, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def ranking_metrics(y_true, scores, target_fpr: float = 0.05) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        f"tpr_at_{round(target_fpr * 100)}pct_fpr": tpr_at_fpr(y_true, scores, target_fpr),
    }
