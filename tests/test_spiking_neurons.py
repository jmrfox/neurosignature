"""Tests for the three spiking test neurons."""

import numpy as np
import pynapple as nap
import pytest

from neurosignature.inputs import InputLayout, StructuredInputFamily
from neurosignature.systems import (
    BallAndStickNeuron,
    LIFNeuron,
    SimulationResult,
    TwoLayerNeuron,
)

LAYOUT = InputLayout(n_groups=8, synapses_per_group=8, n_inhibitory=8)


def _step(duration_ms, amp_pA, dt=0.1):
    return np.full(int(round(duration_ms / dt)), amp_pA)


def test_lif_without_input_or_noise_rests_at_leak_reversal():
    n = LIFNeuron(LAYOUT, noise_pA=0.0)
    res = n.run(duration_ms=200.0, record_voltage=True)
    assert isinstance(res, SimulationResult)
    assert isinstance(res.spikes, nap.TsGroup) and len(res.spikes) == 1
    assert res.n_spikes == 0
    np.testing.assert_allclose(np.asarray(res.voltage)[:, 0], n.E_L, atol=1e-9)


@pytest.mark.parametrize("amp_pA", [300.0, 500.0])
def test_lif_constant_current_matches_textbook_firing_rate(amp_pA):
    n = LIFNeuron(LAYOUT, noise_pA=0.0)
    res = n.run(duration_ms=2000.0, current_pA=_step(2000.0, amp_pA))
    R = 1000.0 / n.g_L  # MOhm, so R * I(nA) is in mV
    tau = n.C / n.g_L
    v_inf = n.E_L + R * amp_pA / 1000.0
    period = n.t_ref_ms + tau * np.log((v_inf - n.V_reset) / (v_inf - n.V_th))
    assert res.n_spikes / 2.0 == pytest.approx(1000.0 / period, rel=0.03)


def test_same_seed_gives_same_spikes_and_other_seed_differs():
    fam = StructuredInputFamily(LAYOUT, duration_ms=1000.0)
    inp = fam.realize({"rate_hz": 20.0}, seed=0)
    n = LIFNeuron(LAYOUT, w_E=3.0, noise_pA=50.0)
    a, b, c = n.run(inp, seed=1), n.run(inp, seed=1), n.run(inp, seed=2)
    np.testing.assert_array_equal(a.spike_times_ms, b.spike_times_ms)
    assert a.n_spikes > 0
    assert not np.array_equal(a.spike_times_ms, c.spike_times_ms)


def test_run_batch_matches_separate_runs():
    fam = StructuredInputFamily(LAYOUT, duration_ms=500.0)
    inputs = [fam.realize({"rate_hz": 20.0}, seed=s) for s in (0, 1)]
    n = BallAndStickNeuron(LAYOUT, placement="clustered", noise_pA=20.0)
    batch = n.run_batch(inputs, seeds=[5, 6])
    for inp, seed, res in zip(inputs, (5, 6), batch):
        np.testing.assert_allclose(res.spike_times_ms, n.run(inp, seed=seed).spike_times_ms)


def test_two_layer_and_lif_share_the_same_soma():
    cur = _step(1000.0, 400.0)
    lif = LIFNeuron(LAYOUT, noise_pA=30.0).run(duration_ms=1000.0, current_pA=cur, seed=3)
    two = TwoLayerNeuron(LAYOUT, noise_pA=30.0).run(duration_ms=1000.0, current_pA=cur, seed=3)
    np.testing.assert_array_equal(lif.spike_times_ms, two.spike_times_ms)


def test_ball_and_stick_placements_respond_identically_to_somatic_current():
    cur = _step(1000.0, 400.0)
    kw = dict(duration_ms=1000.0, current_pA=cur, seed=3, record_voltage=True)
    a = BallAndStickNeuron(LAYOUT, placement="clustered").run(**kw)
    b = BallAndStickNeuron(LAYOUT, placement="spread").run(**kw)
    assert a.n_spikes > 0
    np.testing.assert_array_equal(a.spike_times_ms, b.spike_times_ms)
    np.testing.assert_allclose(np.asarray(a.voltage), np.asarray(b.voltage))


def test_ball_and_stick_placements_put_the_same_number_of_synapses_on_each_compartment():
    a = BallAndStickNeuron(LAYOUT, placement="clustered")
    b = BallAndStickNeuron(LAYOUT, placement="spread")
    np.testing.assert_array_equal(a.synapses_per_compartment(), b.synapses_per_compartment())
    # Clustered: a group's synapses share one compartment. Spread: they do not.
    assert len(set(a.compartment_of_channel[:8])) == 1
    assert len(set(b.compartment_of_channel[:8])) == 8


def test_unknown_placement_is_rejected():
    with pytest.raises(ValueError):
        BallAndStickNeuron(LAYOUT, placement="random")


def test_rewired_spread_keeps_each_group_on_distinct_compartments():
    base = BallAndStickNeuron(LAYOUT, placement="spread")
    for seed in range(5):
        n = BallAndStickNeuron(LAYOUT, placement="spread", rewire_seed=seed)
        comp = n.compartment_of_channel
        np.testing.assert_array_equal(n.synapses_per_compartment(), base.synapses_per_compartment())
        for g in range(LAYOUT.n_groups):
            assert len(set(comp[g * 8 : (g + 1) * 8])) == 8
        assert not np.array_equal(comp, base.compartment_of_channel)


def test_rewiring_only_applies_to_the_spread_placement():
    with pytest.raises(ValueError):
        BallAndStickNeuron(LAYOUT, placement="clustered", rewire_seed=0)
