"""Tests for assembling descriptor vectors from scalar descriptors."""

import numpy as np
import pynapple as nap
from neurosignature.summaries import (
    ReferenceMean,
    ReferenceStd,
    ResidualEnergy,
    ResidualParticipationRatio,
    CrossCorrelationMean,
    TransmissionEfficiency,
    VectorDescriptor,
)


def _make_tsdframe(arr: np.ndarray) -> nap.TsdFrame:
    t_ms = np.arange(arr.shape[0], dtype=float)
    return nap.TsdFrame(t=t_ms, d=arr, time_units="ms")


def test_vector_descriptor_length():
    """VectorDescriptor returns a vector with one entry per descriptor."""
    descriptors = [ReferenceMean(), ReferenceStd(), ResidualEnergy(dt_ms=1.0)]
    vd = VectorDescriptor(descriptors, reference_channel=0)
    traces = _make_tsdframe(np.random.randn(500, 3))
    result = vd.compute(traces)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))


def test_vector_descriptor_reference_mean_value():
    """ReferenceMean via VectorDescriptor matches np.mean of channel 0."""
    arr = np.random.randn(500, 3)
    traces = _make_tsdframe(arr)
    vd = VectorDescriptor([ReferenceMean()], reference_channel=0)
    result = vd.compute(traces)
    np.testing.assert_almost_equal(result[0], np.mean(arr[:, 0]))


def test_cross_correlation_mean():
    """CrossCorrelationMean returns a scalar in [-1, 1]."""
    arr = np.random.randn(500, 4)
    traces = _make_tsdframe(arr)
    v_ref = arr[:, 0]
    val = CrossCorrelationMean().compute(traces, v_ref)
    assert isinstance(val, float)
    assert -1.0 <= val <= 1.0


def test_transmission_efficiency_positive():
    """TransmissionEfficiency (log transform) returns a finite scalar."""
    arr = np.random.randn(300, 4)
    traces = _make_tsdframe(arr)
    v_ref = arr[:, 0]
    val = TransmissionEfficiency().compute(traces, v_ref)
    assert np.isfinite(val)


def test_vector_descriptor_distinguishes_signals():
    """VectorDescriptor distinguishes slow vs fast oscillations."""
    t = np.linspace(0, 100, 1000)
    slow = _make_tsdframe(np.column_stack([np.sin(0.1 * t), np.cos(0.1 * t)]))
    fast = _make_tsdframe(np.column_stack([np.sin(10 * t), np.cos(10 * t)]))
    vd = VectorDescriptor(
        [
            ReferenceMean(),
            ReferenceStd(),
            ResidualEnergy(dt_ms=0.1),
            ResidualParticipationRatio(),
        ],
        reference_channel=0,
    )
    desc_slow = vd.compute(slow)
    desc_fast = vd.compute(fast)
    assert np.linalg.norm(desc_slow - desc_fast) > 0.01
