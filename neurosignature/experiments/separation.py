"""Decide whether a set of features tells two systems apart.

A logistic-regression classifier (a linear rule that assigns each trial to
one of two systems) is trained on part of the trials and tested on the rest
(cross-validation).  Its accuracy is compared with the accuracies obtained
after shuffling which trial belongs to which system (a permutation test);
the p-value is the share of shuffles that do at least as well.

Comparing a signature with the baseline this way answers the Gate A
question directly: does the signature separate systems that the f-I curve,
input resistance and membrane time constant cannot?
"""

from itertools import combinations
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def separability(
    features_a: np.ndarray,
    features_b: np.ndarray,
    n_folds: int = 4,
    n_permutations: int = 199,
    seed: int = 0,
) -> Dict[str, float]:
    """Cross-validated accuracy of telling ``a`` rows from ``b`` rows.

    Args:
        features_a, features_b: One row per trial, same number of columns.
        n_folds: Number of train/test splits.
        n_permutations: Number of label shuffles for the p-value.
        seed: Seed of the splits and shuffles.

    Returns:
        Dict with ``accuracy`` (0.5 is chance) and ``p_value``.
    """
    X = np.vstack([features_a, features_b]).astype(float)
    y = np.r_[np.zeros(len(features_a)), np.ones(len(features_b))]
    folds = min(n_folds, len(features_a), len(features_b))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    score, _, p = permutation_test_score(
        clf, X, y, cv=cv, n_permutations=n_permutations, random_state=seed
    )
    return {"accuracy": float(score), "p_value": float(p)}


def compare_to_baseline(
    signature: Dict[str, np.ndarray],
    baseline: Dict[str, np.ndarray],
    alpha: float = 0.05,
    **kw,
) -> List[Dict]:
    """Separability of every pair of systems, by baseline and by signature.

    Args:
        signature: System name to signature rows.
        baseline: System name to baseline rows (same names).
        alpha: p-value below which a pair counts as separated.
        **kw: Passed to ``separability``.

    Returns:
        One dict per pair with accuracies, p-values and a verdict:
        ``"signature only"``, ``"baseline only"``, ``"both"`` or ``"neither"``.
    """
    rows = []
    for a, b in combinations(list(signature), 2):
        sig = separability(signature[a], signature[b], **kw)
        base = separability(baseline[a], baseline[b], **kw)
        s_ok, b_ok = sig["p_value"] < alpha, base["p_value"] < alpha
        verdict = {
            (True, False): "signature only",
            (False, True): "baseline only",
            (True, True): "both",
            (False, False): "neither",
        }[(s_ok, b_ok)]
        rows.append(
            {
                "a": a,
                "b": b,
                "baseline_accuracy": base["accuracy"],
                "baseline_p": base["p_value"],
                "signature_accuracy": sig["accuracy"],
                "signature_p": sig["p_value"],
                "verdict": verdict,
            }
        )
    return rows
