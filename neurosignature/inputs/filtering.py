"""Turn input event times into binned counts and smooth input currents.

The slow approach evaluates the synaptic kernel over the whole time grid
once for every event.  Here each channel's events are first counted in
time bins, and the counts are then convolved once with a sampled kernel.
An event inside a bin is treated as if it happened at the start of that
bin, so timing is resolved to ``dt_ms``.
"""

from typing import List, Sequence, Union

import numpy as np
import pynapple as nap
from scipy.signal import oaconvolve

from neurosignature.math import alpha_kernel

EventInput = Union[nap.TsGroup, Sequence[np.ndarray]]


def event_times_ms(events: EventInput) -> List[np.ndarray]:
    """Return each channel's event times in milliseconds, in key order.

    Args:
        events: A pynapple ``TsGroup`` (times are stored in seconds by
            pynapple) or a list of arrays of times in milliseconds.

    Returns:
        List with one array of times (ms) per channel.
    """
    if isinstance(events, nap.TsGroup):
        return [np.asarray(events[k].index) * 1000.0 for k in sorted(events.keys())]
    return [np.asarray(t, dtype=float) for t in events]


def bin_events(events: EventInput, duration_ms: float, dt_ms: float) -> np.ndarray:
    """Count events per channel in bins of width ``dt_ms``.

    Args:
        events: Event times per channel (``TsGroup`` or list of arrays in ms).
        duration_ms: Length of the time grid in milliseconds.
        dt_ms: Bin width in milliseconds.

    Returns:
        Integer array of shape ``(n_steps, n_channels)`` with
        ``n_steps = int(round(duration_ms / dt_ms))``.  Events outside
        ``[0, duration_ms)`` are dropped.
    """
    n_steps = int(round(duration_ms / dt_ms))
    times = event_times_ms(events)
    counts = np.zeros((n_steps, len(times)), dtype=np.int64)
    for col, t in enumerate(times):
        if t.size == 0:
            continue
        # A small tolerance keeps times that sit exactly on a bin edge
        # (after the seconds/milliseconds round trip) in that bin.
        idx = np.floor(t / dt_ms + 1e-9).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < n_steps)]
        counts[:, col] = np.bincount(idx, minlength=n_steps)
    return counts


def events_to_currents(
    events: EventInput,
    duration_ms: float,
    dt_ms: float,
    tau_ms: float,
    kernel_length_tau: float = 20.0,
) -> np.ndarray:
    """Filter each channel's events with an alpha-function kernel.

    The kernel is alpha(t) = (t / tau) exp(-t / tau) for t >= 0, so a single
    event produces a bump that peaks at 1/e, ``tau_ms`` after the event.

    Args:
        events: Event times per channel (``TsGroup`` or list of arrays in ms).
        duration_ms: Length of the output in milliseconds.
        dt_ms: Time step in milliseconds.
        tau_ms: Kernel time constant in milliseconds.
        kernel_length_tau: Kernel is cut off after this many time constants
            (at 20 tau the kernel is below 1e-7 of its peak).

    Returns:
        Array of shape ``(n_steps, n_channels)``.
    """
    counts = bin_events(events, duration_ms, dt_ms).astype(float)
    n_steps = counts.shape[0]
    n_kernel = min(n_steps, int(np.ceil(kernel_length_tau * tau_ms / dt_ms)) + 1)
    kernel = alpha_kernel(np.arange(n_kernel) * dt_ms, tau_ms)
    if counts.shape[1] == 0 or n_steps == 0:
        return counts
    out = oaconvolve(counts, kernel[:, None], mode="full", axes=0)[:n_steps]
    # Convolution by FFT leaves tiny round-off where the exact answer is 0.
    out[np.abs(out) < 1e-12] = 0.0
    return out
