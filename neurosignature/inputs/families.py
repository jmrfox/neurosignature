"""Structured input families with interpretable axes.

An input family is a recipe for random input spike trains whose statistics
are set by a few named numbers (the axes).  A point in the family is one
choice of those numbers.  A realisation is one random draw at that point,
fixed by a seed, so the same frozen input can be given to every system.

Axes
----
rate_hz
    Mean event rate of every excitatory input channel, in events per
    second.  The other axes never change this mean, so the total amount of
    excitatory drive is the same everywhere in the family.
clustering (0 to 1)
    How strongly the drive is concentrated onto one group of synapses at a
    time.  Time is cut into windows of ``window_ms``; in each window one
    group, picked at random, is the "focus".  The rate of group ``g`` is
    ``rate_hz * ((1 - c) + c * G * [g is the focus])`` for ``G`` groups.
    At 0 all groups share the drive equally; at 1 all of it goes to the
    focus group.
synchrony (0 to 1)
    The share of each channel's events that are copies of a common
    "mother" event train shared by all channels of the same group.  The
    rest are independent.  The correlation between the event counts of two
    channels in a group is roughly ``synchrony ** 2``.
ei_ratio
    Total inhibitory event rate divided by total excitatory event rate.
    Inhibitory channels fire as independent Poisson trains (each event time
    random and independent of all others) at a constant rate.
"""

import itertools
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pynapple as nap

AXES = ("rate_hz", "clustering", "synchrony", "ei_ratio")


@dataclass(frozen=True)
class InputLayout:
    """How input channels are organised.

    Excitatory channels come first, ordered by group (all channels of group
    0, then group 1, and so on).  Inhibitory channels come last.  A "group"
    is a set of synapses that the family can drive together; each system
    decides where on the cell a group's synapses sit.

    Args:
        n_groups: Number of excitatory groups.
        synapses_per_group: Excitatory channels in each group.
        n_inhibitory: Number of inhibitory channels.
    """

    n_groups: int
    synapses_per_group: int
    n_inhibitory: int = 0

    @property
    def n_excitatory(self) -> int:
        return self.n_groups * self.synapses_per_group

    @property
    def n_channels(self) -> int:
        return self.n_excitatory + self.n_inhibitory

    @property
    def group_of_channel(self) -> np.ndarray:
        """Group index of each excitatory channel, shape ``(n_excitatory,)``."""
        return np.repeat(np.arange(self.n_groups), self.synapses_per_group)

    @property
    def excitatory_channels(self) -> np.ndarray:
        return np.arange(self.n_excitatory)

    @property
    def inhibitory_channels(self) -> np.ndarray:
        return np.arange(self.n_excitatory, self.n_channels)


@dataclass
class StructuredInputFamily:
    """Generator of frozen, reproducible structured input realisations.

    Args:
        layout: Channel organisation shared with the systems under test.
        duration_ms: Length of every realisation in milliseconds.
        window_ms: Length of the windows in which one group is the focus.
        dt_ms: Time resolution used to draw events.
        jitter_ms: Standard deviation of the small timing jitter added to
            each copy of a shared ("mother") event.
        defaults: Axis values used when a point leaves an axis out.
    """

    layout: InputLayout
    duration_ms: float = 5_000.0
    window_ms: float = 50.0
    dt_ms: float = 0.1
    jitter_ms: float = 0.5
    defaults: Dict[str, float] = field(
        default_factory=lambda: {
            "rate_hz": 10.0,
            "clustering": 0.0,
            "synchrony": 0.0,
            "ei_ratio": 0.0,
        }
    )

    @staticmethod
    def grid(**axis_values: List[float]) -> List[Dict[str, float]]:
        """Every combination of the given axis values, as a list of points."""
        names = list(axis_values)
        return [
            dict(zip(names, combo))
            for combo in itertools.product(*(axis_values[n] for n in names))
        ]

    def _resolve(self, point: Dict[str, float]) -> Dict[str, float]:
        unknown = set(point) - set(AXES)
        if unknown:
            raise ValueError(f"Unknown axes {sorted(unknown)}; known axes are {AXES}.")
        values = {**self.defaults, **point}
        for name in ("clustering", "synchrony"):
            if not 0.0 <= values[name] <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {values[name]}.")
        if values["rate_hz"] < 0 or values["ei_ratio"] < 0:
            raise ValueError("rate_hz and ei_ratio must be non-negative.")
        return values

    def group_rates(self, point: Dict[str, float], seed: int) -> np.ndarray:
        """Per-channel event rate of each group over time, in Hz.

        Returns:
            Array of shape ``(n_steps, n_groups)``.
        """
        v = self._resolve(point)
        rng = np.random.default_rng([seed, 0])
        return self._group_rates(v, rng)

    def _group_rates(self, v: Dict[str, float], rng: np.random.Generator) -> np.ndarray:
        G = self.layout.n_groups
        n_steps = int(round(self.duration_ms / self.dt_ms))
        steps_per_window = max(1, int(round(self.window_ms / self.dt_ms)))
        n_windows = int(np.ceil(n_steps / steps_per_window))
        focus = rng.integers(0, G, size=n_windows)
        focus_per_step = np.repeat(focus, steps_per_window)[:n_steps]
        is_focus = focus_per_step[:, None] == np.arange(G)[None, :]
        c = v["clustering"]
        return v["rate_hz"] * ((1.0 - c) + c * G * is_focus)

    def realize(self, point: Dict[str, float], seed: int) -> nap.TsGroup:
        """Draw one frozen realisation at ``point``.

        The random numbers are drawn in a fixed order that does not depend
        on the axis values, so two points with the same seed share their
        randomness ("common random numbers").  This makes differences
        between points less noisy.

        Args:
            point: Axis values; axes left out take ``defaults``.
            seed: Integer that fixes the realisation.

        Returns:
            ``TsGroup`` with one ``Ts`` per channel (times in ms at
            construction), keys ``0 .. n_channels - 1``.
        """
        v = self._resolve(point)
        lay = self.layout
        dt = self.dt_ms
        n_steps = int(round(self.duration_ms / dt))
        rates = self._group_rates(v, np.random.default_rng([seed, 0]))
        p = rates * dt / 1000.0  # probability of an event per step
        s = v["synchrony"]

        times: List[np.ndarray] = []
        for g in range(lay.n_groups):
            rng = np.random.default_rng([seed, 1, g])
            mother_u = rng.random(n_steps, dtype=np.float32)
            mother_steps = np.flatnonzero(mother_u < p[:, g])
            for _ in range(lay.synapses_per_group):
                copy_u = rng.random(mother_steps.size, dtype=np.float32)
                own_u = rng.random(n_steps, dtype=np.float32)
                own_offset = rng.random(n_steps, dtype=np.float32)
                jitter = rng.normal(0.0, self.jitter_ms, mother_steps.size)
                copies = mother_steps[copy_u < s] * dt + jitter[copy_u < s]
                own_steps = np.flatnonzero(own_u < (1.0 - s) * p[:, g])
                own = (own_steps + own_offset[own_steps]) * dt
                t = np.sort(np.concatenate([copies, own]))
                times.append(t[(t >= 0.0) & (t < self.duration_ms)])

        if lay.n_inhibitory:
            inh_rate = v["ei_ratio"] * v["rate_hz"] * lay.n_excitatory / lay.n_inhibitory
            rng = np.random.default_rng([seed, 2])
            for _ in range(lay.n_inhibitory):
                n = rng.poisson(inh_rate * self.duration_ms / 1000.0)
                times.append(np.sort(rng.uniform(0.0, self.duration_ms, n)))

        epoch = nap.IntervalSet(start=0.0, end=self.duration_ms, time_units="ms")
        return nap.TsGroup(
            {i: nap.Ts(t=t, time_units="ms", time_support=epoch) for i, t in enumerate(times)},
            time_support=epoch,
        )

    def realize_many(
        self, point: Dict[str, float], seeds: List[int]
    ) -> List[nap.TsGroup]:
        """One realisation per seed at the same point."""
        return [self.realize(point, s) for s in seeds]

