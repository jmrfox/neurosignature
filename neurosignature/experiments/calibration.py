"""Set a neuron's synaptic strength so it fires at a chosen rate."""

from typing import Callable, Dict, Sequence

import numpy as np

from neurosignature.inputs.families import StructuredInputFamily
from neurosignature.systems.spiking import SpikingNeuron


def mean_rate_hz(
    neuron: SpikingNeuron,
    family: StructuredInputFamily,
    point: Dict[str, float],
    seeds: Sequence[int],
) -> float:
    """Mean firing rate over one trial per seed (input seed = noise seed)."""
    inputs = [family.realize(point, s) for s in seeds]
    results = neuron.run_batch(inputs, list(seeds))
    return float(np.mean([r.n_spikes for r in results]) / (family.duration_ms / 1000.0))


def calibrate_scale(
    make: Callable[[float], SpikingNeuron],
    family: StructuredInputFamily,
    point: Dict[str, float],
    target_hz: float,
    seeds: Sequence[int],
    lo: float,
    hi: float,
    n_iter: int = 14,
) -> float:
    """Find the scale at which ``make(scale)`` fires at ``target_hz``.

    Assumes the rate grows with the scale, and halves the search range
    (on a logarithmic axis) ``n_iter`` times.

    Raises:
        ValueError: if the target rate is not reached between ``lo`` and ``hi``.
    """
    r_lo = mean_rate_hz(make(lo), family, point, seeds)
    r_hi = mean_rate_hz(make(hi), family, point, seeds)
    if not r_lo <= target_hz <= r_hi:
        raise ValueError(
            f"Target {target_hz} Hz is outside [{r_lo:.2f}, {r_hi:.2f}] Hz "
            f"reached for scales [{lo}, {hi}]."
        )
    for _ in range(n_iter):
        mid = float(np.sqrt(lo * hi))
        if mean_rate_hz(make(mid), family, point, seeds) < target_hz:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
