"""Tests for deciding whether features tell two systems apart."""

import numpy as np

from neurosignature.experiments import compare_to_baseline, separability


def _clouds(shift, n=16, d=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (n, d)), rng.normal(shift, 1, (n, d))


def test_well_separated_clouds_are_classified_almost_perfectly():
    a, b = _clouds(shift=3.0)
    res = separability(a, b, n_permutations=99)
    assert res["accuracy"] > 0.9
    assert res["p_value"] <= 0.02


def test_identical_distributions_are_at_chance():
    a, b = _clouds(shift=0.0)
    res = separability(a, b, n_permutations=99)
    assert res["accuracy"] < 0.75
    assert res["p_value"] > 0.05


def test_identical_rows_cannot_be_separated():
    a = np.tile([[1.0, 2.0]], (8, 1))
    res = separability(a, a.copy(), n_permutations=49)
    assert res["accuracy"] <= 0.5
    assert res["p_value"] > 0.05


def test_compare_to_baseline_reports_pairs_the_baseline_misses():
    a_sig, b_sig = _clouds(3.0, seed=1)
    a_base, b_base = _clouds(0.0, seed=2)
    table = compare_to_baseline(
        signature={"A": a_sig, "B": b_sig},
        baseline={"A": a_base, "B": b_base},
        n_permutations=99,
    )
    assert len(table) == 1
    row = table[0]
    assert (row["a"], row["b"]) == ("A", "B")
    assert row["verdict"] == "signature only"


def _input_specific_differences(n_inputs=6, n_repeats=4, d=20, seed=0):
    """Two systems that differ on each input, but in a different direction for every input.

    Seen inputs can be learned; nothing carries over to a new input.
    """
    rng = np.random.default_rng(seed)
    a, b, groups = [], [], []
    for i in range(n_inputs):
        centre, delta = rng.normal(0, 3, d), rng.normal(0, 2, d)
        for _ in range(n_repeats):
            a.append(centre + delta + rng.normal(0, 0.5, d))
            b.append(centre - delta + rng.normal(0, 0.5, d))
            groups.append(i)
    return np.array(a), np.array(b), np.array(groups)


def test_holding_out_whole_inputs_removes_the_optimism_of_shared_inputs():
    a, b, groups = _input_specific_differences()
    shared = separability(a, b, n_permutations=99)  # each matched pair is its own group
    held_out = separability(a, b, groups=groups, n_permutations=99)
    assert shared["accuracy"] > 0.85
    assert held_out["accuracy"] < 0.7
    assert held_out["p_value"] > 0.05


def test_exact_twin_rows_score_exactly_one_half():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (12, 3))
    res = separability(a, a.copy(), n_permutations=99)
    assert res["accuracy"] == 0.5
    assert res["p_value"] > 0.05


def test_rows_must_be_matched_pairs():
    import pytest

    with pytest.raises(ValueError):
        separability(np.zeros((4, 2)), np.zeros((5, 2)))


def test_default_number_of_permutations_allows_p_values_below_one_in_a_hundred():
    a, b = _clouds(shift=3.0)
    res = separability(a, b)
    assert res["p_value"] <= 0.002
    assert res["n_permutations"] >= 999


def test_fast_logistic_fit_agrees_with_scikit_learn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from neurosignature.experiments.separation import fit_logistic

    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (60, 5)) + np.r_[np.zeros((30, 5)), np.full((30, 5), 0.6)]
    y = np.r_[np.zeros(30), np.ones(30)]
    Xt = rng.normal(0.3, 1.2, (200, 5))
    ref = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(X, y).predict(Xt)
    assert np.mean(fit_logistic(X, y)(Xt) == ref) > 0.99
