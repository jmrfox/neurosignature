"""Tests for the baseline: f-I curve, input resistance and membrane time constant."""

import numpy as np
import pytest

from neurosignature.baseline import measure_baseline
from neurosignature.inputs import InputLayout
from neurosignature.systems import BallAndStickNeuron, LIFNeuron

LAYOUT = InputLayout(n_groups=4, synapses_per_group=4, n_inhibitory=2)


def test_point_neuron_passive_properties_match_their_definitions():
    n = LIFNeuron(LAYOUT, noise_pA=0.0)
    base = measure_baseline(n, currents_pA=[0.0, 300.0], n_repeats=1)
    # Input resistance of a single compartment is 1 / g_L; 1/(10 nS) = 100 MOhm.
    assert base.input_resistance_MOhm[0] == pytest.approx(100.0, rel=0.02)
    # Membrane time constant is C / g_L = 200 pF / 10 nS = 20 ms.
    assert base.tau_ms[0] == pytest.approx(20.0, rel=0.05)
    assert base.rates_hz[0, 0] == 0.0
    v_inf = n.E_L + 100.0 * 0.3
    period = n.t_ref_ms + 20.0 * np.log((v_inf - n.V_reset) / (v_inf - n.V_th))
    assert base.rates_hz[0, 1] == pytest.approx(1000.0 / period, rel=0.05)


def test_dendrite_lowers_input_resistance():
    lif = measure_baseline(LIFNeuron(LAYOUT, noise_pA=0.0), currents_pA=[0.0], n_repeats=1)
    bs = measure_baseline(BallAndStickNeuron(LAYOUT, noise_pA=0.0), currents_pA=[0.0], n_repeats=1)
    assert bs.input_resistance_MOhm[0] < 0.9 * lif.input_resistance_MOhm[0]


def test_baseline_features_have_one_row_per_repeat():
    base = measure_baseline(LIFNeuron(LAYOUT), currents_pA=[100.0, 300.0, 500.0], n_repeats=3)
    feats = base.features()
    assert feats.shape == (3, 5)  # three rates, input resistance, time constant
    assert base.feature_names() == [
        "rate@100pA", "rate@300pA", "rate@500pA", "R_in_MOhm", "tau_ms"
    ]
    assert np.all(np.isfinite(feats))


def test_passive_properties_stay_accurate_with_membrane_noise():
    base = measure_baseline(LIFNeuron(LAYOUT, noise_pA=20.0), currents_pA=[0.0], n_repeats=8)
    assert np.all(np.abs(base.input_resistance_MOhm - 100.0) < 15.0)
    assert np.all(np.abs(base.tau_ms - 20.0) < 6.0)
