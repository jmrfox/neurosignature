"""Distances and similarities between spike trains.

All functions take spike times in milliseconds, as a plain array or list,
or as a pynapple ``Ts`` (whose times pynapple stores in seconds).

van Rossum distance (van Rossum 2001, Neural Computation 13:751)
    Each train is turned into a smooth trace by placing a decaying
    exponential, exp(-t / tau), at every spike.  The distance is the root of
    (1 / tau) times the integral of the squared difference of the two traces.
    Small ``tau`` makes it a measure of precise timing; large ``tau`` makes
    it a measure of spike count.  One spike against none gives sqrt(1/2).

Schreiber similarity (Schreiber et al. 2003, Neurocomputing 52:925)
    Each train is smoothed with a Gaussian of width ``sigma`` and the two
    smoothed traces are compared by the cosine of the angle between them
    (1 means identical timing, 0 means no overlap).  The reliability of a
    set of repeated trials is the mean similarity over all pairs of trials.
"""

from itertools import combinations
from typing import Sequence, Union

import numpy as np
import pynapple as nap

SpikeTimes = Union[np.ndarray, Sequence[float], nap.Ts]


def spike_times_ms(train: SpikeTimes) -> np.ndarray:
    """Spike times in milliseconds as a 1-D float array."""
    if isinstance(train, (nap.Ts, nap.Tsd)):
        return np.asarray(train.index, dtype=float) * 1000.0
    return np.asarray(train, dtype=float).ravel()


def _kernel_sum(a: np.ndarray, b: np.ndarray, fn) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(fn(a[:, None] - b[None, :]).sum())


def van_rossum_distance(a: SpikeTimes, b: SpikeTimes, tau_ms: float) -> float:
    """van Rossum distance between two spike trains.

    Uses the exact closed form, which assumes the traces are integrated
    until they have fully decayed:
    D^2 = (1/2) [sum_ij k(a_i - a_j) + sum_ij k(b_i - b_j) - 2 sum_ij k(a_i - b_j)]
    with k(x) = exp(-|x| / tau).

    Args:
        a, b: Spike times in milliseconds.
        tau_ms: Time constant of the exponential, in milliseconds.

    Returns:
        Non-negative distance (dimensionless).
    """
    x, y = spike_times_ms(a), spike_times_ms(b)

    def k(d):
        return np.exp(-np.abs(d) / tau_ms)

    d2 = 0.5 * (_kernel_sum(x, x, k) + _kernel_sum(y, y, k) - 2 * _kernel_sum(x, y, k))
    return float(np.sqrt(max(d2, 0.0)))


def schreiber_similarity(a: SpikeTimes, b: SpikeTimes, sigma_ms: float) -> float:
    """Cosine similarity of two Gaussian-smoothed spike trains.

    The overlap of two Gaussians of width sigma whose centres are x apart is
    proportional to exp(-x^2 / (4 sigma^2)), which gives an exact formula.

    Returns:
        A value in [0, 1], or ``nan`` when either train has no spikes.
    """
    x, y = spike_times_ms(a), spike_times_ms(b)
    if x.size == 0 or y.size == 0:
        return float("nan")

    def k(d):
        return np.exp(-(d**2) / (4.0 * sigma_ms**2))

    return _kernel_sum(x, y, k) / np.sqrt(_kernel_sum(x, x, k) * _kernel_sum(y, y, k))


def schreiber_reliability(trains: Sequence[SpikeTimes], sigma_ms: float) -> float:
    """Mean Schreiber similarity over all pairs of trains.

    Pairs where a train is empty are left out.  Returns ``nan`` when no pair
    can be scored.
    """
    sims = [schreiber_similarity(a, b, sigma_ms) for a, b in combinations(trains, 2)]
    sims = [s for s in sims if np.isfinite(s)]
    return float(np.mean(sims)) if sims else float("nan")
