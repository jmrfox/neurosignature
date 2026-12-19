"""Poisson generalised linear model (GLM) of a neuron's spikes.

A Poisson GLM predicts the expected number of spikes in each time bin as
exp(b + sum of weighted features).  The features here are the recent input
of each synapse group, the recent total inhibitory input, and the neuron's
own recent spikes (spike history), each smoothed by a few "raised cosine"
bumps that cover the recent past (Pillow et al. 2008, Nature 454:995).
Because the model is linear inside the exponential, it cannot represent a
dendrite that responds more than additively to clustered input; how badly
it fails is itself informative.

Fit quality is reported in bits per spike: the gain in log-likelihood over
a model that fires at a constant rate, divided by the number of spikes and
by ln 2.  Zero means the model explains nothing beyond the mean rate.
"""

from typing import List, Optional, Sequence

import numpy as np
import pynapple as nap
from scipy.signal import oaconvolve
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from neurosignature.inputs.families import InputLayout
from neurosignature.inputs.filtering import bin_events


def raised_cosine_basis(n_bases: int, window_bins: int, offset: float = 1.0) -> np.ndarray:
    """Raised cosine bumps evenly spaced on a logarithmic time axis.

    Args:
        n_bases: Number of bumps.
        window_bins: Length of each kernel in bins.
        offset: Shift that keeps log(t + offset) finite at t = 0; a larger
            offset spaces the bumps more evenly in time.

    Returns:
        Array ``(window_bins, n_bases)``; each column is one bump.
    """
    t = np.arange(window_bins, dtype=float)
    x = np.log(t + offset)
    centres = np.linspace(np.log(offset), np.log(window_bins - 1 + offset), n_bases)
    width = (centres[1] - centres[0]) if n_bases > 1 else x[-1] - x[0] + 1.0
    arg = np.clip((x[:, None] - centres[None, :]) * np.pi / (2 * width), -np.pi, np.pi)
    return 0.5 * (1.0 + np.cos(arg))


class PoissonGLM:
    """Poisson GLM driven by grouped synaptic input and spike history.

    Args:
        layout: Input channel organisation (defines the groups).
        bin_ms: Time bin of the model.
        input_window_ms: How far back the input features reach.
        n_input_bases: Bumps per input feature.
        history_window_ms: How far back the spike-history feature reaches.
        n_history_bases: Bumps for the spike history.
        alpha: Strength of the penalty on large weights (L2 penalty).
    """

    def __init__(
        self,
        layout: InputLayout,
        bin_ms: float = 1.0,
        input_window_ms: float = 100.0,
        n_input_bases: int = 5,
        history_window_ms: float = 50.0,
        n_history_bases: int = 4,
        alpha: float = 1e-3,
    ):
        self.layout = layout
        self.bin_ms = bin_ms
        self.input_basis = raised_cosine_basis(n_input_bases, int(round(input_window_ms / bin_ms)))
        self.history_basis = raised_cosine_basis(
            n_history_bases, int(round(history_window_ms / bin_ms))
        )
        self.alpha = alpha
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[PoissonRegressor] = None

    def _spike_counts(self, spikes, duration_ms: float) -> np.ndarray:
        if isinstance(spikes, nap.TsGroup):
            spikes = np.asarray(spikes[0].index) * 1000.0
        return bin_events([np.asarray(spikes, dtype=float)], duration_ms, self.bin_ms)[:, 0]

    def design(self, inputs: nap.TsGroup, spikes, duration_ms: float):
        """Feature matrix and spike counts of one trial.

        Returns:
            ``(X, y)`` with ``X`` of shape ``(n_bins, n_features)``.
        """
        lay = self.layout
        counts = bin_events(inputs, duration_ms, self.bin_ms).astype(float)
        exc = counts[:, : lay.n_excitatory].reshape(-1, lay.n_groups, lay.synapses_per_group)
        drives = [exc.sum(axis=2)]
        if lay.n_inhibitory:
            drives.append(counts[:, lay.n_excitatory :].sum(axis=1, keepdims=True))
        drive = np.concatenate(drives, axis=1)  # (T, n_drives)
        T = drive.shape[0]
        feats = [
            oaconvolve(drive[:, :, None], self.input_basis[:, None, :], axes=0)[:T].reshape(T, -1)
        ]
        y = self._spike_counts(spikes, duration_ms)
        past = np.concatenate([[0.0], y[:-1]])  # strictly earlier bins only
        feats.append(oaconvolve(past[:, None], self.history_basis, axes=0)[:T])
        X = np.concatenate(feats, axis=1)
        X[np.abs(X) < 1e-10] = 0.0
        return X, y

    def _stack(self, inputs: Sequence[nap.TsGroup], spikes: Sequence, duration_ms: float):
        parts = [self.design(x, s, duration_ms) for x, s in zip(inputs, spikes)]
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def fit(self, inputs: Sequence[nap.TsGroup], spikes: Sequence, duration_ms: float) -> "PoissonGLM":
        """Fit to trials given as matching lists of inputs and spike times (ms)."""
        X, y = self._stack(inputs, spikes, duration_ms)
        self.scaler = StandardScaler().fit(X)
        self.model = PoissonRegressor(alpha=self.alpha, max_iter=500)
        self.model.fit(self.scaler.transform(X), y)
        return self

    def predict_counts(self, inputs: nap.TsGroup, spikes, duration_ms: float) -> np.ndarray:
        """Expected spike count per bin for one trial (uses that trial's own spike history)."""
        X, _ = self.design(inputs, spikes, duration_ms)
        return self.model.predict(self.scaler.transform(X))

    def bits_per_spike(self, inputs: Sequence[nap.TsGroup], spikes: Sequence, duration_ms: float) -> float:
        """Log-likelihood gain over a constant-rate model, in bits per spike."""
        if self.model is None:
            raise RuntimeError("Fit the model first.")
        X, y = self._stack(inputs, spikes, duration_ms)
        if y.sum() == 0:
            return float("nan")
        lam = np.maximum(self.model.predict(self.scaler.transform(X)), 1e-12)
        lam0 = y.mean()
        ll = np.sum(y * np.log(lam) - lam)
        ll0 = np.sum(y * np.log(lam0) - lam0)
        return float((ll - ll0) / (y.sum() * np.log(2.0)))


def cross_prediction(
    models: List[PoissonGLM],
    inputs: Sequence[nap.TsGroup],
    spikes_per_system: Sequence[Sequence],
    duration_ms: float,
) -> np.ndarray:
    """Matrix of how well each system's model predicts each system's spikes.

    Entry ``[a, b]`` is model ``a``'s score (bits per spike) on system
    ``b``'s held-out spikes for the same ``inputs``.
    """
    S = len(models)
    out = np.zeros((S, S))
    for a in range(S):
        for b in range(S):
            out[a, b] = models[a].bits_per_spike(inputs, spikes_per_system[b], duration_ms)
    return out
