"""Tests for spike-train distances, checked against closed-form worked examples."""

import numpy as np
import pynapple as nap
import pytest

from neurosignature.metrics import (
    schreiber_reliability,
    schreiber_similarity,
    van_rossum_distance,
)

TAU = 10.0


def test_van_rossum_identical_trains_are_at_zero_distance():
    t = np.array([5.0, 40.0, 41.0, 90.0])
    assert van_rossum_distance(t, t, TAU) == pytest.approx(0.0, abs=1e-12)


def test_van_rossum_one_spike_against_none_is_root_one_half():
    # D^2 = (1/tau) * integral of exp(-2t/tau) dt = 1/2
    assert van_rossum_distance([20.0], [], TAU) == pytest.approx(np.sqrt(0.5))


@pytest.mark.parametrize("shift", [1.0, 10.0, 50.0])
def test_van_rossum_one_shifted_spike(shift):
    # D^2 = 1 - exp(-shift/tau) for two single spikes `shift` apart
    d = van_rossum_distance([20.0], [20.0 + shift], TAU)
    assert d == pytest.approx(np.sqrt(1 - np.exp(-shift / TAU)))


def test_van_rossum_accepts_pynapple_spike_times():
    a = nap.Ts(t=np.array([20.0]), time_units="ms")
    assert van_rossum_distance(a, [], TAU) == pytest.approx(np.sqrt(0.5))


def test_schreiber_similarity_worked_examples():
    sigma = 2.0
    assert schreiber_similarity([10.0, 50.0], [10.0, 50.0], sigma) == pytest.approx(1.0)
    # For single spikes the similarity is exp(-shift^2 / (4 sigma^2)).
    assert schreiber_similarity([10.0], [13.0], sigma) == pytest.approx(np.exp(-9 / 16))
    assert schreiber_similarity([10.0], [500.0], sigma) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(schreiber_similarity([], [10.0], sigma))


def test_schreiber_reliability_is_mean_pairwise_similarity():
    sigma = 2.0
    trains = [[10.0], [10.0], [13.0]]
    expected = (1.0 + np.exp(-9 / 16) + np.exp(-9 / 16)) / 3
    assert schreiber_reliability(trains, sigma) == pytest.approx(expected)
