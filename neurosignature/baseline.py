"""The simple baseline every signature has to beat.

Three classical measurements, all made by injecting current into the soma:

f-I curve
    Firing rate (f) for each of several constant injected currents (I).
Input resistance
    The steady change in somatic voltage per unit of a small negative
    injected current (MOhm = mV / nA).
Membrane time constant
    How fast the voltage approaches that steady change, from a fit of
    V(t) = V0 + dV (1 - exp(-t / tau)) to the voltage after the current
    step starts.

If two systems differ in these numbers, they can be told apart without any
signature.  A signature adds something only when it separates systems that
the baseline does not.
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy.optimize import curve_fit

from neurosignature.systems.spiking import SpikingNeuron


@dataclass
class Baseline:
    """Baseline measurements, one row per repeat (each with its own noise seed).

    Attributes:
        currents_pA: Injected currents of the f-I curve.
        rates_hz: Firing rate per repeat and current, ``(n_repeats, n_currents)``.
        input_resistance_MOhm: Per repeat, ``(n_repeats,)``.
        tau_ms: Membrane time constant per repeat, ``(n_repeats,)``.
    """

    currents_pA: np.ndarray
    rates_hz: np.ndarray
    input_resistance_MOhm: np.ndarray
    tau_ms: np.ndarray

    def features(self) -> np.ndarray:
        """Feature matrix ``(n_repeats, n_currents + 2)``: rates, R_in, tau."""
        return np.column_stack([self.rates_hz, self.input_resistance_MOhm, self.tau_ms])

    def feature_names(self) -> List[str]:
        return [f"rate@{c:g}pA" for c in self.currents_pA] + ["R_in_MOhm", "tau_ms"]


def _charging_curve(t, v0, dv, tau):
    return v0 + dv * (1.0 - np.exp(-t / tau))


def measure_baseline(
    neuron: SpikingNeuron,
    currents_pA: Sequence[float] = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0),
    step_ms: float = 1000.0,
    settle_ms: float = 100.0,
    probe_pA: float = -50.0,
    probe_ms: float = 400.0,
    n_repeats: int = 4,
    n_sweeps: int = 10,
    seed: int = 0,
) -> Baseline:
    """Measure the f-I curve, input resistance and membrane time constant.

    Args:
        neuron: Any spiking neuron with ``run_batch``.
        currents_pA: Current amplitudes of the f-I curve.
        step_ms: Duration of each f-I step; the rate is counted after the
            first ``settle_ms``.
        settle_ms: Time before the passive probe starts, and time skipped
            at the start of each f-I step.
        probe_pA: Negative current used for the passive properties
            (negative so that the neuron does not spike; large enough that
            the voltage change stands well above the membrane noise).
        probe_ms: Duration of the passive probe.
        n_repeats: Repeats with different noise seeds.
        n_sweeps: Probe sweeps averaged within each repeat, as is done in
            recordings to reduce the effect of membrane noise.
        seed: First noise seed; repeat ``r`` uses ``seed + r``.
    """
    currents = np.asarray(currents_pA, dtype=float)
    dt = neuron.dt_ms
    seeds = [seed + r for r in range(n_repeats)]

    # f-I curve: every (repeat, current) pair is one trial.
    n_steps = int(round(step_ms / dt))
    trial_seeds = [s * 1000 + i for s in seeds for i in range(len(currents))]
    trial_currents = np.tile(currents, n_repeats)
    cur = np.broadcast_to(trial_currents, (n_steps, trial_currents.size)).copy()
    results = neuron.run_batch([None] * len(trial_seeds), trial_seeds, current_pA=cur)
    counted_s = (step_ms - settle_ms) / 1000.0
    rates = np.array(
        [np.sum(r.spike_times_ms >= settle_ms) / counted_s for r in results]
    ).reshape(n_repeats, len(currents))

    # Passive probe: rest for settle_ms, then a small negative step.
    n_settle = int(round(settle_ms / dt))
    n_probe = int(round(probe_ms / dt))
    probe = np.zeros(n_settle + n_probe)
    probe[n_settle:] = probe_pA
    sweep_seeds = [s * 1000 + 500 + k for s in seeds for k in range(n_sweeps)]
    sweeps = neuron.run_batch(
        [None] * len(sweep_seeds), sweep_seeds, current_pA=probe, record_voltage=True
    )
    soma = np.array([np.asarray(r.voltage)[:, 0] for r in sweeps])
    mean_traces = soma.reshape(n_repeats, n_sweeps, -1).mean(axis=1)
    r_in, taus = [], []
    t = np.arange(n_probe) * dt
    tail = max(1, n_probe // 4)
    for v in mean_traces:
        v_rest = v[n_settle // 2 : n_settle].mean()
        v_step = v[n_settle:]
        dv = v_step[-tail:].mean() - v_rest
        r_in.append(dv / (probe_pA / 1000.0))  # mV / nA = MOhm
        # The time constant is bounded to a physiological range so that a
        # noisy trace cannot send the fit off to absurd values.
        p, _ = curve_fit(
            _charging_curve,
            t,
            v_step,
            p0=(v_rest, dv, 10.0),
            bounds=([-np.inf, -np.inf, 0.5], [np.inf, np.inf, probe_ms]),
            maxfev=10_000,
        )
        taus.append(abs(p[2]))
    return Baseline(currents, rates, np.array(r_in), np.array(taus))
