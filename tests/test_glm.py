"""Tests for the Poisson GLM and cross-prediction between systems."""

import numpy as np
import pytest

from neurosignature.inputs import InputLayout, StructuredInputFamily, bin_events
from neurosignature.models import PoissonGLM

LAYOUT = InputLayout(n_groups=2, synapses_per_group=4, n_inhibitory=0)
FAMILY = StructuredInputFamily(LAYOUT, duration_ms=5000.0, window_ms=100.0)


def _inputs(seeds):
    return [FAMILY.realize({"rate_hz": 10.0, "clustering": 0.8}, seed=s) for s in seeds]


def _driven_spikes(inp, group, seed):
    """Spikes whose rate rises after events on one group's channels."""
    counts = bin_events(inp, FAMILY.duration_ms, 1.0)
    drive = counts[:, group * 4 : (group + 1) * 4].sum(axis=1).astype(float)
    kernel = np.exp(-np.arange(30) / 8.0)
    filt = np.convolve(drive, kernel)[: drive.size]
    lam = 0.01 * np.exp(0.8 * filt)  # expected spikes per 1 ms bin
    rng = np.random.default_rng(seed)
    bins = np.flatnonzero(rng.random(drive.size) < np.minimum(lam, 0.9))
    return bins + 0.5


def _poisson_spikes(seed, rate_hz=15.0):
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate_hz * FAMILY.duration_ms / 1000.0)
    return np.sort(rng.uniform(0, FAMILY.duration_ms, n))


def test_glm_learns_input_dependence_and_predicts_held_out_spikes():
    train, test = _inputs(range(6)), _inputs([20, 21])
    glm = PoissonGLM(LAYOUT).fit(train, [_driven_spikes(x, 0, k) for k, x in enumerate(train)], FAMILY.duration_ms)
    score = glm.bits_per_spike(test, [_driven_spikes(x, 0, 9 + k) for k, x in enumerate(test)], FAMILY.duration_ms)
    # Clearly above zero; spikes that ignore the input score within +/- 0.05.
    # This synthetic neuron gives 0.13 to 0.22 bits per spike across seeds.
    assert score > 0.1


def test_glm_finds_nothing_in_spikes_that_ignore_the_input():
    # With few spikes the fitted model over-fits and scores slightly below
    # zero on new data; with enough data the score is close to zero.
    train, test = _inputs(range(10)), _inputs([20, 21])
    glm = PoissonGLM(LAYOUT).fit(train, [_poisson_spikes(k) for k in range(10)], FAMILY.duration_ms)
    score = glm.bits_per_spike(test, [_poisson_spikes(10 + k) for k in range(2)], FAMILY.duration_ms)
    assert abs(score) < 0.05


def test_a_model_predicts_its_own_system_better_than_a_different_system():
    train, test = _inputs(range(6)), _inputs([20, 21])
    glm_a = PoissonGLM(LAYOUT).fit(train, [_driven_spikes(x, 0, k) for k, x in enumerate(train)], FAMILY.duration_ms)
    on_a = glm_a.bits_per_spike(test, [_driven_spikes(x, 0, 20 + k) for k, x in enumerate(test)], FAMILY.duration_ms)
    on_b = glm_a.bits_per_spike(test, [_driven_spikes(x, 1, 20 + k) for k, x in enumerate(test)], FAMILY.duration_ms)
    assert on_a > on_b + 0.2
