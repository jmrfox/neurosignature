"""Paired comparison: every system is run on identical frozen inputs.

For each point of an input family and each input seed, one input
realisation is drawn and given unchanged to every system.  Each system is
run several times on it with different noise seeds (the same noise seeds
for every system).  Comparing the systems' spikes on the same input keeps
the link between input and output that is lost when each system is
described only by statistics of its own output.

The noise floor of a distance is the distance between two runs of the same
system on the same input with different noise.  The excess distance of two
systems is their distance minus the mean of their two noise floors, so an
identical copy of a system has an excess distance of zero.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pynapple as nap

from neurosignature.inputs.families import StructuredInputFamily
from neurosignature.metrics.spike_trains import (
    schreiber_reliability,
    schreiber_similarity,
    van_rossum_distance,
)
from neurosignature.systems.spiking import SpikingNeuron


@dataclass
class PairedRun:
    """Spike times of every system on every frozen input.

    Attributes:
        names: System names, in order.
        points: Input-family points, in order.
        input_seeds: Seeds of the input realisations.
        noise_seeds: Noise seed of each trial, ``(n_points, n_inputs, n_noise)``;
            identical for every system.
        inputs: The frozen inputs, ``inputs[p][i]``.
        spikes: Object array ``(n_systems, n_points, n_inputs, n_noise)`` of
            spike-time arrays in ms.
        duration_ms: Trial length.
    """

    names: List[str]
    points: List[Dict[str, float]]
    input_seeds: List[int]
    noise_seeds: np.ndarray
    inputs: List[List[nap.TsGroup]]
    spikes: np.ndarray
    duration_ms: float

    def _index(self, system: Union[int, str]) -> int:
        return self.names.index(system) if isinstance(system, str) else int(system)

    def counts(self) -> np.ndarray:
        """Spike counts, ``(n_systems, n_points, n_inputs, n_noise)``."""
        return np.vectorize(len, otypes=[float])(self.spikes)

    def rates_hz(self) -> np.ndarray:
        """Mean firing rate per system and point, ``(n_systems, n_points)``."""
        return self.counts().mean(axis=(2, 3)) / (self.duration_ms / 1000.0)

    def reliability(self, sigma_ms: float = 3.0) -> np.ndarray:
        """Schreiber reliability across noise repeats, averaged over inputs.

        Returns ``(n_systems, n_points)``; 1 means identical spike timing on
        every repeat.
        """
        S, P, I, _ = self.spikes.shape
        out = np.full((S, P), np.nan)
        for s in range(S):
            for p in range(P):
                vals = [schreiber_reliability(list(self.spikes[s, p, i]), sigma_ms) for i in range(I)]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    out[s, p] = np.mean(vals)
        return out

    def _pair_distance(self, a, b, metric: str, **kw) -> float:
        if metric == "van_rossum":
            return van_rossum_distance(a, b, kw.get("tau_ms", 10.0))
        if metric == "schreiber":
            return 1.0 - schreiber_similarity(a, b, kw.get("sigma_ms", 3.0))
        raise ValueError(f"Unknown metric {metric!r}; use 'van_rossum' or 'schreiber'.")

    def cell_distances(self, metric: str = "van_rossum", **kw) -> np.ndarray:
        """Distance per system pair and frozen input.

        For every (point, input) cell, the distance between system ``a``'s
        trial with noise ``r`` and system ``b``'s trial with noise ``r'`` is
        averaged over all ``r != r'``, so the diagonal is the noise floor.

        Returns:
            ``(n_systems, n_systems, n_points, n_inputs)``.
        """
        S, P, I, R = self.spikes.shape
        if R < 2:
            raise ValueError("At least two noise repeats are needed.")
        D = np.full((S, S, P, I), np.nan)
        for a in range(S):
            for b in range(a, S):
                for p in range(P):
                    for i in range(I):
                        vals = [
                            self._pair_distance(self.spikes[a, p, i, r], self.spikes[b, p, i, q], metric, **kw)
                            for r in range(R)
                            for q in range(R)
                            if r != q
                        ]
                        vals = [v for v in vals if np.isfinite(v)]
                        D[a, b, p, i] = D[b, a, p, i] = np.mean(vals) if vals else np.nan
        return D

    def distance_matrix(self, metric: str = "van_rossum", **kw) -> np.ndarray:
        """Mean distance between systems on the same inputs, ``(n_systems, n_systems)``."""
        return np.nanmean(self.cell_distances(metric, **kw), axis=(2, 3))

    def excess_distance(self, metric: str = "van_rossum", **kw) -> Dict[str, np.ndarray]:
        """Distance above the noise floor, with its standard error.

        For each frozen input, excess(a, b) = D(a, b) - (D(a, a) + D(b, b)) / 2.

        Returns:
            Dict with ``"mean"`` and ``"sem"`` (standard error of the mean
            over frozen inputs), each ``(n_systems, n_systems)``, and
            ``"cells"`` with the per-input values.
        """
        D = self.cell_distances(metric, **kw)
        diag = np.einsum("aapi->api", D)
        excess = D - 0.5 * (diag[:, None] + diag[None, :])
        S = D.shape[0]
        cells = excess.reshape(S, S, -1)
        n = np.sum(np.isfinite(cells), axis=2)
        mean = np.nanmean(cells, axis=2)
        sem = np.nanstd(cells, axis=2, ddof=1) / np.sqrt(np.maximum(n, 1))
        return {"mean": mean, "sem": sem, "cells": excess}

    def signature_features(
        self, system: Union[int, str], points: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        """Response-surface features, one row per trial.

        Each row is one (input seed, noise repeat) pair; each column is the
        firing rate (Hz) at one point of the family.

        Args:
            system: System index or name.
            points: Indices of the points to keep (default: all).
        """
        s = self._index(system)
        c = self.counts()[s] / (self.duration_ms / 1000.0)  # (P, I, R)
        if points is not None:
            c = c[list(points)]
        P = c.shape[0]
        return c.reshape(P, -1).T


def run_paired(
    systems: Dict[str, SpikingNeuron],
    family: StructuredInputFamily,
    points: Sequence[Dict[str, float]],
    input_seeds: Sequence[int],
    n_noise: int = 4,
    noise_seed: int = 10_000,
) -> PairedRun:
    """Run every system on the same frozen inputs.

    Args:
        systems: Name to neuron.
        family: Input family that draws the frozen inputs.
        points: Points of the family to test.
        input_seeds: One frozen input per seed and point.
        n_noise: Repeats per frozen input, each with its own noise seed.
        noise_seed: Base of the noise seeds.
    """
    points = list(points)
    P, I, R = len(points), len(input_seeds), n_noise
    inputs = [[family.realize(pt, s) for s in input_seeds] for pt in points]
    noise = noise_seed + np.arange(P * I * R).reshape(P, I, R)
    names = list(systems)
    spikes = np.empty((len(names), P, I, R), dtype=object)
    for k, name in enumerate(names):
        neuron = systems[name]
        for p in range(P):
            batch_inputs = [inputs[p][i] for i in range(I) for _ in range(R)]
            results = neuron.run_batch(
                batch_inputs, [int(x) for x in noise[p].ravel()], duration_ms=family.duration_ms
            )
            for j, res in enumerate(results):
                spikes[k, p, j // R, j % R] = res.spike_times_ms
    return PairedRun(names, points, list(input_seeds), noise, inputs, spikes, family.duration_ms)
