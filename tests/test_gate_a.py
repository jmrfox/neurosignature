"""End-to-end check of the Gate A pipeline on a very small configuration."""

import numpy as np

from neurosignature.experiments.gate_a import SYSTEM_NAMES, GateAConfig, run_gate_a


def test_small_gate_a_run_produces_every_result():
    cfg = GateAConfig(
        n_groups=4,
        synapses_per_group=4,
        n_inhibitory=4,
        duration_ms=800.0,
        clustering=[0.0, 1.0],
        synchrony=[0.0],
        n_inputs=3,
        n_noise=2,
        n_glm_train_inputs=2,
        calibrate=False,
        baseline_currents_pA=[200.0, 400.0],
        n_permutations=9,
    )
    res = run_gate_a(cfg)
    S = len(SYSTEM_NAMES)
    assert res.names == SYSTEM_NAMES
    assert res.rates_hz.shape == (S, 2)
    assert res.van_rossum["mean"].shape == (S, S)
    assert res.glm_scores.shape == (S, S)
    assert len(res.separation_signature) == S * (S - 1) // 2
    # The two ball-and-stick placements have exactly the same baseline.
    np.testing.assert_array_equal(
        res.baselines["bs_clustered"].features(), res.baselines["bs_spread"].features()
    )
    np.testing.assert_array_equal(
        res.baselines["point"].features(), res.baselines["two_layer"].features()
    )
