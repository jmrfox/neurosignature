"""Gate A: does the version 2 signature separate the three test neurons?

Four systems are compared (the third test neuron comes in two placements):

* ``point``: point LIF neuron.
* ``two_layer``: two-layer subunit neuron with the same soma as ``point``.
* ``bs_clustered`` and ``bs_spread``: ball-and-stick neuron with NMDA-like
  synapses, clustered or spread; the same cell with the input channels
  wired to different compartments.

Each neuron's synaptic strength is calibrated so that it fires at the same
rate on a reference input (no clustering, no synchrony).  The two
ball-and-stick placements share one strength, because on the reference
input they are statistically the same neuron.

By construction the baseline (somatic current injection) cannot tell
``point`` from ``two_layer``, nor ``bs_clustered`` from ``bs_spread``.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from neurosignature.baseline import Baseline, measure_baseline
from neurosignature.experiments.calibration import calibrate_scale
from neurosignature.experiments.paired import PairedRun, run_paired
from neurosignature.experiments.separation import compare_to_baseline
from neurosignature.inputs.families import InputLayout, StructuredInputFamily
from neurosignature.models.glm import PoissonGLM, cross_prediction
from neurosignature.systems.spiking import (
    BallAndStickNeuron,
    LIFNeuron,
    SpikingNeuron,
    TwoLayerNeuron,
)

SYSTEM_NAMES = ["point", "two_layer", "bs_clustered", "bs_spread"]


@dataclass
class GateAConfig:
    """Settings of the Gate A experiment (defaults are those used in the notebook)."""

    n_groups: int = 8
    synapses_per_group: int = 8
    n_inhibitory: int = 16
    duration_ms: float = 4000.0
    reference: Dict[str, float] = field(
        default_factory=lambda: {"rate_hz": 10.0, "clustering": 0.0, "synchrony": 0.0, "ei_ratio": 0.25}
    )
    clustering: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    synchrony: List[float] = field(default_factory=lambda: [0.0, 0.5])
    n_inputs: int = 6
    n_noise: int = 4
    n_glm_train_inputs: int = 4
    target_hz: float = 10.0
    calibrate: bool = True
    noise_pA: float = 20.0
    baseline_currents_pA: List[float] = field(default_factory=lambda: [100.0, 200.0, 300.0, 400.0, 500.0])
    van_rossum_tau_ms: float = 10.0
    schreiber_sigma_ms: float = 3.0
    n_permutations: int = 999
    seed: int = 0

    @property
    def layout(self) -> InputLayout:
        return InputLayout(self.n_groups, self.synapses_per_group, self.n_inhibitory)

    def points(self) -> List[Dict[str, float]]:
        grid = StructuredInputFamily.grid(clustering=self.clustering, synchrony=self.synchrony)
        return [{**self.reference, **p} for p in grid]


@dataclass
class GateAResult:
    """Everything Gate A measured."""

    config: GateAConfig
    scales: Dict[str, float]
    systems: Dict[str, SpikingNeuron]
    run: PairedRun
    baselines: Dict[str, Baseline]
    rates_hz: np.ndarray
    reliability: np.ndarray
    van_rossum: Dict[str, np.ndarray]
    schreiber: Dict[str, np.ndarray]
    glm_scores: np.ndarray
    separation_signature: List[Dict]
    separation_reference_only: List[Dict]
    separation_rate_and_passive: Optional[List[Dict]] = None

    @property
    def names(self) -> List[str]:
        return self.run.names


def _makers(cfg: GateAConfig):
    lay = cfg.layout
    common = dict(noise_pA=cfg.noise_pA)
    return {
        "point": lambda k: LIFNeuron(lay, w_E=k, **common),
        "two_layer": lambda k: TwoLayerNeuron(lay, g_sub_max=k, **common),
        "bs": lambda k: BallAndStickNeuron(lay, placement="clustered", w_A=k, w_N=k, **common),
    }


def build_systems(cfg: GateAConfig, family: StructuredInputFamily):
    """Calibrated systems and their synaptic scales."""
    makers = _makers(cfg)
    defaults = {"point": 2.7, "two_layer": 6.5, "bs": 2.2}
    scales = {}
    calib_seeds = [cfg.seed + 900 + k for k in range(4)]
    for key, make in makers.items():
        if cfg.calibrate:
            scales[key] = calibrate_scale(
                make, family, cfg.reference, cfg.target_hz, calib_seeds, lo=0.2, hi=50.0, n_iter=12
            )
        else:
            scales[key] = defaults[key]
    lay = cfg.layout
    systems = {
        "point": makers["point"](scales["point"]),
        "two_layer": makers["two_layer"](scales["two_layer"]),
        "bs_clustered": makers["bs"](scales["bs"]),
        "bs_spread": BallAndStickNeuron(
            lay, placement="spread", w_A=scales["bs"], w_N=scales["bs"], noise_pA=cfg.noise_pA
        ),
    }
    scales = {
        "point": scales["point"],
        "two_layer": scales["two_layer"],
        "bs_clustered": scales["bs"],
        "bs_spread": scales["bs"],
    }
    return systems, scales


def run_gate_a(cfg: Optional[GateAConfig] = None, verbose: bool = False) -> GateAResult:
    """Run the whole Gate A experiment."""
    cfg = cfg or GateAConfig()

    def say(msg):
        if verbose:
            print(msg, flush=True)

    family = StructuredInputFamily(cfg.layout, duration_ms=cfg.duration_ms)
    say("Calibrating synaptic strengths ...")
    systems, scales = build_systems(cfg, family)

    points = cfg.points()
    input_seeds = [cfg.seed + k for k in range(cfg.n_inputs)]
    say(f"Running {len(systems)} systems x {len(points)} points x {cfg.n_inputs} inputs x {cfg.n_noise} repeats ...")
    run = run_paired(systems, family, points, input_seeds, n_noise=cfg.n_noise, noise_seed=cfg.seed + 10_000)

    say("Measuring baselines ...")
    n_rows = cfg.n_inputs * cfg.n_noise  # same number of rows as the signature
    baselines = {
        name: measure_baseline(n, currents_pA=cfg.baseline_currents_pA, n_repeats=n_rows, seed=cfg.seed + 20_000)
        for name, n in systems.items()
    }

    say("Computing distances ...")
    vr = run.excess_distance("van_rossum", tau_ms=cfg.van_rossum_tau_ms)
    vr["matrix"] = run.distance_matrix("van_rossum", tau_ms=cfg.van_rossum_tau_ms)
    sc = run.excess_distance("schreiber", sigma_ms=cfg.schreiber_sigma_ms)
    sc["matrix"] = run.distance_matrix("schreiber", sigma_ms=cfg.schreiber_sigma_ms)

    say("Fitting Poisson GLMs ...")
    glm_scores = _glm_cross_prediction(run, cfg)

    say("Testing separation against the baseline ...")
    ref_index = [i for i, p in enumerate(points) if p["clustering"] == 0.0 and p["synchrony"] == 0.0]
    sig = {n: run.signature_features(n) for n in run.names}
    ref = {n: run.signature_features(n, ref_index) for n in run.names}
    base = {n: baselines[n].features() for n in run.names}
    # Signature rows are (frozen input, noise repeat) pairs, ordered input
    # by input; rows that share a frozen input form one group and are held
    # out together.  Baseline rows are independent repeats (no input), so
    # each matched pair of baseline rows is its own group.
    input_groups = np.repeat(np.arange(cfg.n_inputs), cfg.n_noise)
    kw = dict(n_permutations=cfg.n_permutations, seed=cfg.seed, signature_groups=input_groups)
    sep_sig = compare_to_baseline(sig, base, **kw)
    sep_ref = compare_to_baseline(ref, base, **kw)
    base_plus_ref = {n: np.hstack([base[n], ref[n]]) for n in run.names}
    sep_brr = compare_to_baseline(sig, base_plus_ref, baseline_groups=input_groups, **kw)

    return GateAResult(
        config=cfg,
        scales=scales,
        systems=systems,
        run=run,
        baselines=baselines,
        rates_hz=run.rates_hz(),
        reliability=run.reliability(cfg.schreiber_sigma_ms),
        van_rossum=vr,
        schreiber=sc,
        glm_scores=glm_scores,
        separation_signature=sep_sig,
        separation_reference_only=sep_ref,
        separation_rate_and_passive=sep_brr,
    )


def _glm_cross_prediction(run: PairedRun, cfg: GateAConfig) -> np.ndarray:
    """Fit one GLM per system on the first inputs; score every system on the rest."""
    P, I, R = run.spikes.shape[1:]
    n_train = min(cfg.n_glm_train_inputs, I - 1)
    train_cells = [(p, i, r) for p in range(P) for i in range(n_train) for r in range(min(R, 2))]
    test_cells = [(p, i, 0) for p in range(P) for i in range(n_train, I)]
    models = []
    for s in range(len(run.names)):
        glm = PoissonGLM(cfg.layout)
        glm.fit(
            [run.inputs[p][i] for p, i, _ in train_cells],
            [run.spikes[s, p, i, r] for p, i, r in train_cells],
            run.duration_ms,
        )
        models.append(glm)
    test_inputs = [run.inputs[p][i] for p, i, _ in test_cells]
    test_spikes = [[run.spikes[s, p, i, r] for p, i, r in test_cells] for s in range(len(run.names))]
    return cross_prediction(models, test_inputs, test_spikes, run.duration_ms)
