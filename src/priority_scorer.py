"""
Module 6 : Score de priorité final.
=====================================
Combine un ratio d'utilité observé, l'extrémité de la note et des mots-clés
négatifs pour produire une liste d'avis à examiner.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def compute_priority_score(
    df,
    helpfulness_signal=None,
    rating_extremity=None,
    negative_keyword_count=None,
    weights=None,
):
    """
    Calcule le score de priorité pour chaque avis.

    Parameters
    ----------
    df : DataFrame des avis
    helpfulness_signal : array, ratio de votes d'utilité observé
    rating_extremity : array, éloignement de la note par rapport à 3
    negative_keyword_count : array, nombre de mots-clés négatifs détectés
    weights : dict avec clés "helpfulness", "rating_extremity", "negative_keywords"

    Returns
    -------
    scores : Series avec le score de priorité
    """
    if weights is None:
        weights = {
            "helpfulness": 0.4,
            "rating_extremity": 0.3,
            "negative_keywords": 0.3,
        }

    n=len(df)
    score=np.zeros(n)

    if helpfulness_signal is not None:
        h=np.array(helpfulness_signal)
        h=(h-h.min())/(h.max()-h.min()+1e-10)
        score += weights["helpfulness"] * h

    if rating_extremity is not None:
        extremity = np.array(rating_extremity)
        extremity=(extremity-extremity.min())/(extremity.max()-extremity.min()+1e-10)
        score += weights["rating_extremity"] * extremity

    if negative_keyword_count is not None:
        neg= np.array(negative_keyword_count,dtype=float)
        neg = (neg-neg.min())/(neg.max()-neg.min()+1e-10)
        score += weights["negative_keywords"]*neg

    return pd.Series(score, index=df.index, name="priority_score")


def get_top_reviews(df, scores, n=10, product_id=None):
    """
    Retourne les top N avis par score de priorité.
    Optionnellement filtré par produit.
    """
    result = df.copy()
    result["priority_score"] = scores

    if product_id is not None:
        result=result[result["ProductId"] == product_id]

    top = result.nlargest(n,"priority_score")
    return top[["ProductId","Score","Summary","Text","priority_score","HelpfulnessNumerator", "HelpfulnessDenominator"]]


def evaluate_precision_at_k(
    y_true,
    scores,
    k_values=(5, 10, 20, 50),
    valid_mask=None,
):
    """
    Évalue les labels connus parmi les k avis les mieux classés.

    ``valid_mask`` exclut les avis sans étiquette fiable de la précision et
    renvoie leur proportion dans le top-k via ``Coverage@k``.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores):
        raise ValueError("y_true et scores doivent être des vecteurs de même longueur.")

    if valid_mask is None:
        valid_mask = np.ones(len(scores), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.ndim != 1 or len(valid_mask) != len(scores):
            raise ValueError("valid_mask doit avoir la même longueur que scores.")

    results = {}
    sorted_indices = np.argsort(-scores)

    for k in k_values:
        if k <= 0:
            raise ValueError("Chaque valeur de k doit être strictement positive.")
        top_k_indices = sorted_indices[:k]
        known_indices = top_k_indices[valid_mask[top_k_indices]]
        results[f"P@{k}"] = (
            float(y_true[known_indices].mean()) if len(known_indices) else np.nan
        )
        results[f"Coverage@{k}"] = (
            len(known_indices) / len(top_k_indices) if len(top_k_indices) else 0.0
        )

    return results
