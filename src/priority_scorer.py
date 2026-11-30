"""
Module 6 : Score de priorité final.
=====================================
Combine : probabilité d'utilité, incohérence texte/note,
aspects négatifs critiques → liste « top N avis à lire ».
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def compute_priority_score(
    df,
    helpfulness_proba=None,
    incoherence_score=None,
    negative_aspect_count=None,
    weights=None,
):
    """
    Calcule le score de priorité pour chaque avis.

    Parameters
    ----------
    df : DataFrame des avis
    helpfulness_proba : array, probabilité d'utilité (module 2)
    incoherence_score : array, score d'incohérence texte/note (module 1)
    negative_aspect_count : array, nombre d'aspects négatifs (module 3)
    weights : dict avec clés "helpfulness", "incoherence", "negative_aspects"

    Returns
    -------
    scores : Series avec le score de priorité
    """
    if weights is None:
        weights = {
            "helpfulness": 0.4,
            "incoherence": 0.3,
            "negative_aspects": 0.3,
        }

    n=len(df)
    score=np.zeros(n)

    if helpfulness_proba is not None:
        h=np.array(helpfulness_proba)
        h=(h-h.min())/(h.max()-h.min()+1e-10)
        score += weights["helpfulness"] * h

    if incoherence_score is not None:
        inc = np.array(incoherence_score)
        inc=(inc-inc.min())/(inc.max()-inc.min()+1e-10)
        score += weights["incoherence"] * inc

    if negative_aspect_count is not None:
        neg= np.array(negative_aspect_count,dtype=float)
        neg = (neg-neg.min())/(neg.max()-neg.min()+1e-10)
        score += weights["negative_aspects"]*neg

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


def evaluate_precision_at_k(y_true, scores, k_values=(5, 10, 20, 50)):
    """
    Évalue la précision : parmi les top-k avis priorisés,
    combien sont réellement utiles ?
    """
    results={}
    sorted_indices = np.argsort(-scores)

    for k in k_values:
        top_k_indices=sorted_indices[:k]
        precision = y_true.iloc[top_k_indices].mean() if hasattr(y_true,'iloc') else y_true[top_k_indices].mean()
        results[f"P@{k}"] = precision

    return results
