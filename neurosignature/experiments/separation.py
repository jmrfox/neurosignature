"""Decide whether a set of features tells two systems apart.

A logistic-regression classifier (a linear rule that assigns each trial to
one of two systems) is trained on part of the trials and tested on the rest
(cross-validation).  Its accuracy is compared with the accuracies obtained
after swapping which trial belongs to which system (a permutation test);
the p-value is the share of swaps that do at least as well.

The rows of the two systems must come in matched pairs: row k of system A
and row k of system B were made under the same conditions (in Gate A, the
same frozen input and the same noise seed).  Pairs are organised in
groups, for example all pairs that share one frozen input.

* Cross-validation holds out whole groups, so the classifier is always
  tested on inputs it has never seen.  This measures how well it tells the
  systems apart on new inputs.
* The permutation test swaps the two labels within each matched pair, at
  random and independently for each pair.  This is the valid shuffle when
  rows that share an input are not independent.

Comparing a signature with the baseline this way answers the Gate A
question directly: does the signature separate systems that the f-I curve,
input resistance and membrane time constant cannot?
"""

from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float = 1.0, n_iter: int = 25):
    """Penalised logistic regression fitted by Newton's method.

    Minimises 0.5 * |w|^2 + C * sum(log-loss) with an unpenalised intercept,
    on features standardised with the training mean and standard deviation.
    This is the same model as scikit-learn's ``LogisticRegression(C=C)``
    after ``StandardScaler``, but much faster for the thousands of small
    fits a permutation test needs.

    Returns:
        A function that predicts 0/1 labels for new rows.
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    penalty = np.r_[0.0, np.full(Z.shape[1] - 1, 1.0 / C)]
    for _ in range(n_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        grad = Z.T @ (p - y) + penalty * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(penalty) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break

    def predict(Xn):
        Zn = np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd])
        return (Zn @ w > 0).astype(float)

    return predict


def _cv_accuracy(X, y, splits) -> float:
    correct = 0
    for train, test in splits:
        if len(np.unique(y[train])) < 2:
            pred = np.full(len(test), y[train][0])
        else:
            pred = fit_logistic(X[train], y[train])(X[test])
        correct += np.sum(pred == y[test])
    return correct / len(y)


def separability(
    features_a: np.ndarray,
    features_b: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_folds: int = 6,
    n_permutations: int = 999,
    seed: int = 0,
) -> Dict[str, float]:
    """Cross-validated accuracy of telling ``a`` rows from ``b`` rows.

    Args:
        features_a, features_b: Matched rows, one per trial; row k of each
            was made under the same conditions.  Same shape.
        groups: Group of each matched pair, shape ``(n_rows,)``; pairs of one
            group are always held out together.  Default: every pair is its
            own group.
        n_folds: Number of train/test splits when there are more groups than
            this; with this many groups or fewer, each group is held out in
            turn.
        n_permutations: Number of random label swaps for the p-value.  With
            ``n`` swaps the smallest possible p-value is ``1 / (n + 1)``.
        seed: Seed of the swaps.

    Returns:
        Dict with ``accuracy`` (0.5 is chance), ``p_value`` and
        ``n_permutations``.
    """
    A = np.asarray(features_a, dtype=float)
    B = np.asarray(features_b, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"Rows must come in matched pairs; got shapes {A.shape} and {B.shape}.")
    n = len(A)
    g = np.arange(n) if groups is None else np.asarray(groups)
    if g.shape != (n,):
        raise ValueError("groups must have one entry per matched pair.")
    X = np.vstack([A, B])
    y = np.r_[np.zeros(n), np.ones(n)]
    g2 = np.r_[g, g]
    n_groups = len(np.unique(g))
    splitter = LeaveOneGroupOut() if n_groups <= n_folds else GroupKFold(n_splits=n_folds)
    splits = list(splitter.split(X, y, g2))
    score = _cv_accuracy(X, y, splits)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_permutations):
        swap = rng.random(n) < 0.5
        y_perm = y.copy()
        y_perm[:n][swap], y_perm[n:][swap] = 1.0, 0.0
        if _cv_accuracy(X, y_perm, splits) >= score:
            exceed += 1
    p = (exceed + 1) / (n_permutations + 1)
    return {"accuracy": float(score), "p_value": float(p), "n_permutations": int(n_permutations)}


def compare_to_baseline(
    signature: Dict[str, np.ndarray],
    baseline: Dict[str, np.ndarray],
    alpha: float = 0.05,
    signature_groups: Optional[np.ndarray] = None,
    baseline_groups: Optional[np.ndarray] = None,
    **kw,
) -> List[Dict]:
    """Separability of every pair of systems, by baseline and by signature.

    Args:
        signature: System name to signature rows (matched across systems).
        baseline: System name to baseline rows (same names, matched).
        alpha: p-value below which a pair counts as separated.
        signature_groups, baseline_groups: Groups of the matched rows, passed
            to ``separability``.
        **kw: Passed to ``separability``.

    Returns:
        One dict per pair with accuracies, p-values and a verdict:
        ``"signature only"``, ``"baseline only"``, ``"both"`` or ``"neither"``.
    """
    rows = []
    for a, b in combinations(list(signature), 2):
        sig = separability(signature[a], signature[b], groups=signature_groups, **kw)
        base = separability(baseline[a], baseline[b], groups=baseline_groups, **kw)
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
