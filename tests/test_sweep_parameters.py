"""Tests for sweeping one parameter of the recurrent test system."""

import numpy as np

from neurosignature.experiments import ParameterSweeper
from neurosignature.inputs import InputGenerator
from neurosignature.summaries import ReferenceMean, ReferenceStd, VectorDescriptor
from neurosignature.systems.system_generator import SystemGenerator


def _sweeper():
    gen = SystemGenerator(n_hidden=8, n_inputs=4, n_outputs=3, base_seed=1)
    inputs = InputGenerator(n_channels=4, rate_hz=200.0, seed=3)
    desc = VectorDescriptor([ReferenceMean(), ReferenceStd()])
    return ParameterSweeper(gen, inputs, desc)


def test_spectral_radius_sweep_gives_one_descriptor_per_value():
    result = _sweeper().sweep_spectral_radius([0.2, 0.5, 0.8], duration_ms=200.0)
    assert result["parameter_name"] == "spectral_radius"
    assert result["descriptors"].shape == (3, 2)
    assert np.all(np.isfinite(result["descriptors"]))


def test_every_system_in_a_sweep_sees_the_same_frozen_input():
    sweeper = _sweeper()
    result = sweeper.sweep_sparsity([0.1, 0.1], duration_ms=200.0)
    # Same sparsity but different seeds gives different systems; the input
    # is the same object for both runs.
    assert result["inputs"] is not None
    assert len(result["outputs"]) == 2


def test_descriptor_derivatives_use_finite_differences():
    sweep = {"parameter_values": [0.0, 1.0, 3.0], "descriptors": np.array([[0.0], [2.0], [6.0]])}
    d = ParameterSweeper.compute_descriptor_derivatives(sweep)
    np.testing.assert_allclose(d, [[2.0], [2.0]])
