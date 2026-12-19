"""Tests for the structured input family with interpretable axes."""

import numpy as np
import pynapple as nap
import pytest

from neurosignature.inputs import InputLayout, StructuredInputFamily, bin_events

LAYOUT = InputLayout(n_groups=4, synapses_per_group=5, n_inhibitory=4)
DURATION = 4_000.0


def _family(**kw):
    defaults = dict(layout=LAYOUT, duration_ms=DURATION, window_ms=50.0)
    defaults.update(kw)
    return StructuredInputFamily(**defaults)


def _counts(group, dt=1.0):
    return bin_events(group, DURATION, dt)


def test_layout_orders_excitatory_channels_by_group_then_inhibitory():
    assert LAYOUT.n_excitatory == 20
    assert LAYOUT.n_channels == 24
    assert list(LAYOUT.group_of_channel[:6]) == [0, 0, 0, 0, 0, 1]
    assert list(LAYOUT.inhibitory_channels) == [20, 21, 22, 23]


def test_same_point_and_seed_gives_identical_spikes():
    fam = _family()
    point = {"rate_hz": 10.0, "clustering": 0.5, "synchrony": 0.3, "ei_ratio": 0.5}
    a, b = fam.realize(point, seed=7), fam.realize(point, seed=7)
    c = fam.realize(point, seed=8)
    assert isinstance(a, nap.TsGroup) and len(a) == LAYOUT.n_channels
    for k in a.keys():
        np.testing.assert_array_equal(a[k].index, b[k].index)
    assert any(len(a[k]) != len(c[k]) or not np.array_equal(a[k].index, c[k].index) for k in a.keys())


@pytest.mark.parametrize("clustering,synchrony", [(0.0, 0.0), (1.0, 0.0), (0.0, 0.8), (1.0, 0.8)])
def test_excitatory_rate_per_channel_does_not_depend_on_structure(clustering, synchrony):
    fam = _family()
    point = {"rate_hz": 10.0, "clustering": clustering, "synchrony": synchrony, "ei_ratio": 0.0}
    counts = _counts(fam.realize(point, seed=1))
    rate = counts[:, : LAYOUT.n_excitatory].sum() / LAYOUT.n_excitatory / (DURATION / 1000.0)
    assert rate == pytest.approx(10.0, rel=0.1)


def _top_group_share(group):
    """Share of excitatory events, per 50 ms window, that fall in the busiest group."""
    counts = _counts(group)[:, : LAYOUT.n_excitatory]
    per_group = counts.reshape(-1, 50, LAYOUT.n_groups, LAYOUT.synapses_per_group).sum(axis=(1, 3))
    total = per_group.sum(axis=1)
    keep = total > 0
    return float(np.mean(per_group[keep].max(axis=1) / total[keep]))


def test_full_clustering_puts_each_window_of_drive_into_one_group():
    fam = _family()
    spread = _top_group_share(fam.realize({"rate_hz": 20.0, "clustering": 0.0}, seed=2))
    clustered = _top_group_share(fam.realize({"rate_hz": 20.0, "clustering": 1.0}, seed=2))
    assert clustered == pytest.approx(1.0)
    assert spread < 0.6


def _mean_pair_correlation(group, dt=2.0):
    counts = _counts(group, dt)[:, : LAYOUT.synapses_per_group]  # channels of group 0
    c = np.corrcoef(counts.T)
    return float(c[np.triu_indices_from(c, k=1)].mean())


def test_synchrony_raises_correlation_between_channels_of_a_group():
    fam = _family()
    low = _mean_pair_correlation(fam.realize({"rate_hz": 20.0, "synchrony": 0.0}, seed=3))
    high = _mean_pair_correlation(fam.realize({"rate_hz": 20.0, "synchrony": 0.8}, seed=3))
    assert abs(low) < 0.05
    assert high > 0.4


def test_ei_ratio_sets_total_inhibitory_events_relative_to_excitatory():
    fam = _family()
    counts = _counts(fam.realize({"rate_hz": 10.0, "ei_ratio": 0.5}, seed=4))
    exc = counts[:, : LAYOUT.n_excitatory].sum()
    inh = counts[:, LAYOUT.n_excitatory :].sum()
    assert inh / exc == pytest.approx(0.5, rel=0.15)


def test_unknown_axis_is_rejected():
    with pytest.raises(ValueError):
        _family().realize({"loudness": 1.0}, seed=0)


def test_grid_lists_every_combination_of_axis_values():
    points = StructuredInputFamily.grid(clustering=[0.0, 1.0], synchrony=[0.0, 0.5, 1.0])
    assert len(points) == 6
    assert {"clustering": 1.0, "synchrony": 0.5} in points


def _shared_fraction(a, b, channels):
    """Share of the events of ``a`` (on the given channels) that also occur in ``b``."""
    shared = total = 0
    for ch in channels:
        ta, tb = np.asarray(a[ch].index), np.asarray(b[ch].index)
        total += ta.size
        shared += np.isin(ta, tb).sum()
    return shared / total


def test_points_with_the_same_seed_share_their_random_draws():
    fam = _family()
    exc = range(LAYOUT.n_excitatory)
    lo = fam.realize({"rate_hz": 10.0}, seed=0)
    hi = fam.realize({"rate_hz": 11.0}, seed=0)
    # Raising the rate only adds events: every event at 10 Hz is kept at 11 Hz.
    assert _shared_fraction(lo, hi, exc) == 1.0
    c0 = fam.realize({"rate_hz": 10.0, "clustering": 0.0}, seed=0)
    c1 = fam.realize({"rate_hz": 10.0, "clustering": 0.25}, seed=0)
    assert _shared_fraction(c0, c1, exc) > 0.6
    e0 = fam.realize({"rate_hz": 10.0, "ei_ratio": 0.5}, seed=0)
    e1 = fam.realize({"rate_hz": 10.0, "ei_ratio": 0.6}, seed=0)
    assert _shared_fraction(e0, e1, LAYOUT.inhibitory_channels) == 1.0
