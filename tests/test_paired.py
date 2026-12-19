"""Tests for running several systems on identical frozen inputs and comparing spikes."""

import numpy as np
import pytest

from neurosignature.experiments import run_paired
from neurosignature.inputs import InputLayout, StructuredInputFamily
from neurosignature.systems import LIFNeuron

LAYOUT = InputLayout(n_groups=4, synapses_per_group=8, n_inhibitory=4)
FAMILY = StructuredInputFamily(LAYOUT, duration_ms=2000.0)
POINTS = StructuredInputFamily.grid(rate_hz=[15.0], synchrony=[0.0, 0.5])


@pytest.fixture(scope="module")
def run():
    lif = LIFNeuron(LAYOUT, w_E=2.5)
    systems = {"a": lif, "a_copy": lif, "strong": LIFNeuron(LAYOUT, w_E=4.0)}
    return run_paired(systems, FAMILY, POINTS, input_seeds=[0, 1, 2], n_noise=3)


def test_every_system_gets_the_same_frozen_inputs(run):
    assert run.spikes.shape == (3, 2, 3, 3)  # systems, points, inputs, noise
    # The same neuron under two names, with the same inputs and noise seeds,
    # produces exactly the same spikes.
    for p in range(2):
        for i in range(3):
            for r in range(3):
                np.testing.assert_array_equal(run.spikes[0, p, i, r], run.spikes[1, p, i, r])


def test_rates_have_one_value_per_system_and_point(run):
    rates = run.rates_hz()
    assert rates.shape == (3, 2)
    assert np.all(rates[2] > rates[0])


def test_reliability_is_between_zero_and_one(run):
    rel = run.reliability(sigma_ms=3.0)
    assert rel.shape == (3, 2)
    assert np.all((rel > 0) & (rel <= 1))


def test_distance_to_an_identical_system_equals_the_noise_floor(run):
    D = run.distance_matrix("van_rossum", tau_ms=10.0)
    assert D.shape == (3, 3)
    np.testing.assert_allclose(D, D.T)
    excess = run.excess_distance("van_rossum", tau_ms=10.0)
    assert excess["mean"][0, 1] == pytest.approx(0.0, abs=1e-9)
    assert excess["mean"][0, 2] > 5 * excess["sem"][0, 2]


def test_signature_features_have_one_row_per_trial(run):
    feats = run.signature_features(0)
    assert feats.shape == (9, 2)  # 3 inputs x 3 noise repeats; one rate per point


def test_signature_rows_are_ordered_by_input_then_noise_repeat(run):
    feats = run.signature_features(2)
    counts = run.counts()[2] / (run.duration_ms / 1000.0)  # (points, inputs, repeats)
    for i in range(3):
        for r in range(3):
            np.testing.assert_array_equal(feats[i * 3 + r], counts[:, i, r])
