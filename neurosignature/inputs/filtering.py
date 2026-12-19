"""Turn input event times into binned counts and smooth input currents.

The slow approach evaluates the synaptic kernel over the whole time grid
once for every event.  ``events_to_currents`` gives the same values with
two convolutions per channel (see its docstring).  ``bin_events`` counts
events per time bin; an event inside a bin is counted in that bin.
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

    The result equals evaluating the kernel at every grid time for every
    event, including events that fall between grid points, but it costs two
    convolutions per channel instead of one kernel evaluation per event.
    It uses the identity, for an event a delay d before grid point m,
    alpha(j dt + d) = exp(-d/tau) alpha(j dt) + (d/tau) exp(-d/tau) exp(-j dt/tau),
    so each event adds a weight to an alpha-kernel train and another to an
    exponential-kernel train, both starting at grid point m.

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
    n_steps = int(round(duration_ms / dt_ms))
    times = event_times_ms(events)
    w_alpha = np.zeros((n_steps, len(times)))
    w_exp = np.zeros((n_steps, len(times)))
    for col, t in enumerate(times):
        if t.size == 0:
            continue
        m = np.ceil(t / dt_ms - 1e-9).astype(np.int64)  # first grid point at or after the event
        d = np.maximum(m * dt_ms - t, 0.0)  # delay from the event to that grid point
        keep = (m >= 0) & (m < n_steps)
        m, d = m[keep], d[keep]
        decay = np.exp(-d / tau_ms)
        w_alpha[:, col] = np.bincount(m, weights=decay, minlength=n_steps)
        w_exp[:, col] = np.bincount(m, weights=(d / tau_ms) * decay, minlength=n_steps)
    if len(times) == 0 or n_steps == 0:
        return w_alpha
    n_kernel = min(n_steps, int(np.ceil(kernel_length_tau * tau_ms / dt_ms)) + 1)
    t_k = np.arange(n_kernel) * dt_ms
    k_alpha = alpha_kernel(t_k, tau_ms)
    k_exp = np.exp(-t_k / tau_ms)
    out = oaconvolve(w_alpha, k_alpha[:, None], mode="full", axes=0)[:n_steps]
    out += oaconvolve(w_exp, k_exp[:, None], mode="full", axes=0)[:n_steps]
    # Convolution by FFT leaves tiny round-off where the exact answer is 0.
    out[np.abs(out) < 1e-12] = 0.0
    return out
