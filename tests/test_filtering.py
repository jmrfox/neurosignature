"""Tests for turning input event times into smooth input currents."""

import time

import numpy as np
import pytest
import pynapple as nap

from neurosignature.inputs.filtering import bin_events, events_to_currents


def _group(times_ms_per_channel, duration_ms):
    epoch = nap.IntervalSet(start=0.0, end=duration_ms, time_units="ms")
    return nap.TsGroup(
        {
            i: nap.Ts(t=np.asarray(t, dtype=float), time_units="ms")
            for i, t in enumerate(times_ms_per_channel)
        },
        time_support=epoch,
    )


def test_bin_events_counts_each_event_in_its_time_bin():
    group = _group([[0.0, 2.5, 2.7], [9.9]], duration_ms=10.0)
    counts = bin_events(group, duration_ms=10.0, dt_ms=1.0)
    assert counts.shape == (10, 2)
    assert counts[0, 0] == 1
    assert counts[2, 0] == 2
    assert counts[9, 1] == 1
    assert counts.sum() == 4


def test_single_event_gives_alpha_function_with_peak_one_over_e_at_tau():
    # Worked example: alpha(t) = (t/tau) exp(-t/tau) peaks at t = tau with value 1/e.
    group = _group([[10.0]], duration_ms=100.0)
    current = events_to_currents(group, duration_ms=100.0, dt_ms=1.0, tau_ms=5.0)
    assert current.shape == (100, 1)
    assert np.all(current[:11, 0] == 0.0)
    assert np.argmax(current[:, 0]) == 15
    np.testing.assert_allclose(current[15, 0], np.exp(-1.0), rtol=1e-12)


def test_two_events_add_linearly():
    one = events_to_currents(_group([[10.0]], 60.0), 60.0, 1.0, 5.0)
    other = events_to_currents(_group([[20.0]], 60.0), 60.0, 1.0, 5.0)
    both = events_to_currents(_group([[10.0, 20.0]], 60.0), 60.0, 1.0, 5.0)
    np.testing.assert_allclose(both, one + other, atol=1e-12)


def test_filtering_many_events_is_fast():
    rng = np.random.default_rng(0)
    duration_ms = 20_000.0
    times = [np.sort(rng.uniform(0, duration_ms, 2_000)) for _ in range(50)]
    group = _group(times, duration_ms)
    start = time.perf_counter()
    current = events_to_currents(group, duration_ms, dt_ms=1.0, tau_ms=10.0)
    elapsed = time.perf_counter() - start
    assert current.shape == (20_000, 50)
    assert elapsed < 1.0


def _per_event_formula(times_ms, duration_ms, dt_ms, tau_ms):
    """The original method: evaluate the alpha kernel at every grid time for every event."""
    t_grid = np.arange(int(round(duration_ms / dt_ms))) * dt_ms
    out = np.zeros_like(t_grid)
    for e in times_ms:
        x = (t_grid - e) / tau_ms
        out += np.where(x > 0, x * np.exp(-x), 0.0)
    return out


@pytest.mark.parametrize("dt_ms,tau_ms", [(0.1, 5.0), (1.0, 5.0), (0.5, 1.0), (1.0, 10.0)])
def test_fast_filtering_matches_the_per_event_formula_for_events_between_grid_points(dt_ms, tau_ms):
    rng = np.random.default_rng(3)
    duration_ms = 300.0
    times = np.sort(rng.uniform(0, duration_ms, 200))
    fast = events_to_currents([times], duration_ms, dt_ms, tau_ms)[:, 0]
    slow = _per_event_formula(times, duration_ms, dt_ms, tau_ms)
    # The only difference left is the kernel being cut off after 20 time
    # constants, where it is below 1e-7 of its peak.
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-6 * slow.max())
