"""Tests for setting a neuron's synaptic strength to reach a target firing rate."""

import pytest

from neurosignature.experiments import calibrate_scale, mean_rate_hz
from neurosignature.inputs import InputLayout, StructuredInputFamily
from neurosignature.systems import LIFNeuron

LAYOUT = InputLayout(n_groups=4, synapses_per_group=8, n_inhibitory=4)


def test_calibrated_lif_fires_near_the_target_rate():
    fam = StructuredInputFamily(LAYOUT, duration_ms=2000.0)
    point = {"rate_hz": 10.0}

    def make(scale):
        return LIFNeuron(LAYOUT, w_E=scale)

    scale = calibrate_scale(make, fam, point, target_hz=15.0, seeds=[0, 1], lo=0.5, hi=20.0)
    rate = mean_rate_hz(make(scale), fam, point, seeds=[0, 1])
    assert rate == pytest.approx(15.0, abs=1.5)


def test_calibration_refuses_a_target_outside_the_search_range():
    fam = StructuredInputFamily(LAYOUT, duration_ms=500.0)
    with pytest.raises(ValueError):
        calibrate_scale(
            lambda s: LIFNeuron(LAYOUT, w_E=s), fam, {"rate_hz": 10.0},
            target_hz=10.0, seeds=[0], lo=0.01, hi=0.02,
        )
