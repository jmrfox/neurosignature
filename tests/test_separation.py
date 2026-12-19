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
