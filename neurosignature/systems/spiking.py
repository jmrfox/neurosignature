"""Small spiking test neurons whose differences are known by design.

Three neurons share one soma, a leaky integrate-and-fire (LIF) unit: the
membrane voltage leaks back to rest, and when it reaches a threshold the
neuron emits a spike and the voltage is reset.

* ``LIFNeuron``: every excitatory synapse acts directly on the soma, so
  where a synapse sits does not matter.
* ``TwoLayerNeuron``: the two-layer model of Poirazi, Brannon and Mel
  (2003).  Excitatory synapses are grouped into dendritic "subunits"; each
  subunit passes its summed input through an S-shaped (sigmoid) function
  before the soma adds the subunits up.  Concentrating input onto one
  subunit therefore changes the output even when the total input is fixed.
* ``BallAndStickNeuron``: a soma attached to an unbranched dendrite cut into
  compartments.  Each excitatory synapse has a fast AMPA-like conductance
  and a slow NMDA-like conductance; the NMDA-like conductance is blocked by
  magnesium at rest and unblocks when the local dendrite is depolarised,
  which makes the dendrite's response supralinear (more than the sum of
  its parts) when many nearby synapses are active together.  With
  ``placement="clustered"`` all synapses of an input group share one
  compartment; with ``placement="spread"`` they are spread across
  compartments.  The two placements put the same number of synapses on
  every compartment, so they are the same cell and differ only in which
  input channel lands where.

All inhibitory synapses act on the soma.  Somatic noise is an
Ornstein-Uhlenbeck current (random current that is smooth over
``noise_tau_ms``), drawn from its own seed, so repeated runs on one frozen
input measure how reliable the neuron's output is.

The default synaptic strengths make each neuron fire at about 10 spikes
per second for an 8 x 8 excitatory layout with 16 inhibitory inputs, driven
at 10 events per second per input with no clustering or synchrony and an
inhibitory-to-excitatory event ratio of 0.25.  Use
``neurosignature.experiments.calibrate_scale`` for other settings.

Units: time ms, voltage mV, conductance nS, capacitance pF, current pA.
With these units C dV/dt = I is consistent (pA / pF = mV / ms).
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pynapple as nap
from numba import njit
from scipy.signal import lfilter

from neurosignature.inputs.families import InputLayout
from neurosignature.inputs.filtering import bin_events


@dataclass
class SimulationResult:
    """Output of one simulated trial.

    Attributes:
        spikes: ``TsGroup`` with one unit (key 0): the soma's spike times.
        voltage: ``TsdFrame`` of membrane voltage per compartment (column 0
            is the soma), or ``None`` when voltage was not recorded.
    """

    spikes: nap.TsGroup
    voltage: Optional[nap.TsdFrame] = None

    @property
    def spike_times_ms(self) -> np.ndarray:
        return np.asarray(self.spikes[0].index, dtype=float) * 1000.0

    @property
    def n_spikes(self) -> int:
        return int(len(self.spikes[0]))


def _exp_filter(x: np.ndarray, tau_ms: float, dt_ms: float) -> np.ndarray:
    """Sum of decaying exponentials, one per event, along axis 0.

    An event counted at step n adds 1 at step n, which then decays by
    exp(-dt/tau) per step.
    """
    a = np.exp(-dt_ms / tau_ms)
    return lfilter([1.0], [1.0, -a], x, axis=0)


class SpikingNeuron:
    """Shared soma, synapse bookkeeping and simulation loop.

    Subclasses define ``n_targets``, ``_exc_matrix`` (excitatory channel to
    target), ``n_compartments`` and ``_integrate``.

    Args:
        layout: Input channel organisation.
        C: Soma capacitance (pF).
        g_L: Soma leak conductance (nS).
        E_L: Leak reversal potential, i.e. resting voltage (mV).
        V_th: Spike threshold (mV).
        V_reset: Voltage after a spike (mV).
        t_ref_ms: Refractory period after a spike (ms).
        E_E, E_I: Excitatory and inhibitory reversal potentials (mV).
        tau_E_ms, tau_I_ms: Decay times of AMPA-like and inhibitory synapses.
        w_I: Inhibitory conductance added per input event (nS).
        noise_pA: Standard deviation of the somatic noise current.
        noise_tau_ms: Correlation time of the noise current.
        dt_ms: Integration time step.
    """

    def __init__(
        self,
        layout: InputLayout,
        *,
        C: float = 200.0,
        g_L: float = 10.0,
        E_L: float = -70.0,
        V_th: float = -50.0,
        V_reset: float = -60.0,
        t_ref_ms: float = 2.0,
        E_E: float = 0.0,
        E_I: float = -75.0,
        tau_E_ms: float = 2.0,
        tau_I_ms: float = 5.0,
        w_I: float = 1.0,
        noise_pA: float = 20.0,
        noise_tau_ms: float = 5.0,
        dt_ms: float = 0.1,
    ):
        self.layout = layout
        self.C, self.g_L, self.E_L = C, g_L, E_L
        self.V_th, self.V_reset, self.t_ref_ms = V_th, V_reset, t_ref_ms
        self.E_E, self.E_I = E_E, E_I
        self.tau_E_ms, self.tau_I_ms, self.w_I = tau_E_ms, tau_I_ms, w_I
        self.noise_pA, self.noise_tau_ms = noise_pA, noise_tau_ms
        self.dt_ms = dt_ms

    # Subclass interface -------------------------------------------------
    n_compartments = 1
    compartment_names: List[str] = ["soma"]

    @property
    def n_targets(self) -> int:
        raise NotImplementedError

    def _exc_matrix(self) -> np.ndarray:
        """Matrix of shape ``(n_excitatory, n_targets)``."""
        raise NotImplementedError

    def _integrate(self, exc, inh_g, I_ext, record, index):
        raise NotImplementedError

    # Public interface ---------------------------------------------------
    def run(
        self,
        inputs: Optional[nap.TsGroup] = None,
        *,
        seed: int = 0,
        duration_ms: Optional[float] = None,
        current_pA: Optional[np.ndarray] = None,
        record_voltage: bool = False,
    ) -> SimulationResult:
        """Simulate one trial.

        Args:
            inputs: Input event trains, one per channel of ``layout``.  May be
                ``None`` for current injection only.
            seed: Seed for the somatic noise.
            duration_ms: Trial length; taken from ``inputs`` when omitted.
            current_pA: Current injected into the soma at every time step,
                shape ``(n_steps,)``.
            record_voltage: Also return the voltage of every compartment.
        """
        return self.run_batch(
            [inputs],
            [seed],
            duration_ms=duration_ms,
            current_pA=current_pA,
            record_voltage=record_voltage,
        )[0]

    def run_batch(
        self,
        inputs: Sequence[Optional[nap.TsGroup]],
        seeds: Sequence[int],
        *,
        duration_ms: Optional[float] = None,
        current_pA: Optional[np.ndarray] = None,
        record_voltage: bool = False,
    ) -> List[SimulationResult]:
        """Simulate several trials at once (one per seed).

        ``inputs`` has one entry per seed (the same ``TsGroup`` may be
        repeated to measure trial-to-trial reliability).  The trials are
        integrated together, which is much faster than running them one by
        one.
        """
        if len(inputs) != len(seeds):
            raise ValueError("inputs and seeds must have the same length.")
        B = len(seeds)
        dt = self.dt_ms
        if duration_ms is None:
            if current_pA is not None:
                duration_ms = len(current_pA) * dt
            else:
                ts = next(i for i in inputs if i is not None).time_support
                duration_ms = float((ts["end"][0] - ts["start"][0]) * 1000.0)
        n_steps = int(round(duration_ms / dt))

        # Bin and filter each distinct input once; ``index`` maps every trial
        # to its input, so noise repeats of one input share that work.
        lay = self.layout
        M = self._exc_matrix()
        keys: dict = {}
        unique: dict = {}
        index = np.zeros(B, dtype=np.int64)
        for b, inp in enumerate(inputs):
            if id(inp) not in keys:
                keys[id(inp)] = len(keys)
                unique[keys[id(inp)]] = inp
            index[b] = keys[id(inp)]
        U = len(unique)
        exc = np.zeros((n_steps, U, self.n_targets))
        inh = np.zeros((n_steps, U))
        for u, inp in unique.items():
            if inp is None:
                continue
            if len(inp) != lay.n_channels:
                raise ValueError(f"Expected {lay.n_channels} input channels, got {len(inp)}.")
            counts = bin_events(inp, duration_ms, dt)
            exc[:, u, :] = counts[:, : lay.n_excitatory] @ M
            inh[:, u] = counts[:, lay.n_excitatory :].sum(axis=1)
        inh_g = self.w_I * _exp_filter(inh, self.tau_I_ms, dt)

        I_ext = np.zeros((n_steps, B))
        if current_pA is not None:
            cur = np.asarray(current_pA, dtype=float)
            I_ext += cur[:n_steps, None] if cur.ndim == 1 else cur[:n_steps]
        if self.noise_pA > 0:
            a = np.exp(-dt / self.noise_tau_ms)
            for b, seed in enumerate(seeds):
                xi = np.random.default_rng(seed).standard_normal(n_steps)
                drive = self.noise_pA * np.sqrt(1 - a**2) * xi
                I_ext[:, b] += lfilter([1.0], [1.0, -a], drive)

        spike_steps, V = self._integrate(exc, inh_g, I_ext, record_voltage, index)

        epoch = nap.IntervalSet(start=0.0, end=duration_ms, time_units="ms")
        t_ms = np.arange(n_steps) * dt
        results = []
        for b in range(B):
            times = (np.asarray(spike_steps[b], dtype=float) + 1.0) * dt
            spikes = nap.TsGroup(
                {0: nap.Ts(t=times, time_units="ms", time_support=epoch)},
                time_support=epoch,
            )
            voltage = None
            if record_voltage:
                voltage = nap.TsdFrame(
                    t=t_ms, d=V[:, b, :], time_units="ms", columns=self.compartment_names
                )
            results.append(SimulationResult(spikes=spikes, voltage=voltage))
        return results

    # Helpers ------------------------------------------------------------
    def _coupling(self):
        """Linear part of the membrane currents: I = V @ K + k0.

        The base neuron is a single compartment (the soma).  Subclasses with
        a dendrite override this.
        """
        K = np.array([[-self.g_L]])
        k0 = np.array([self.g_L * self.E_L])
        cap = np.array([self.C])
        return K, k0, cap

    def _loop(self, g_E_soma, inh_g, I_ext, record, index, g_dend=None, g_nmda=None):
        """Explicit Euler integration with threshold, reset and refractoriness.

        Args:
            g_E_soma: Excitatory conductance on the soma, ``(n_steps, U)``
                for ``U`` distinct inputs.
            inh_g: Inhibitory conductance on the soma, ``(n_steps, U)``.
            I_ext: Injected plus noise current, ``(n_steps, B)``.
            record: Keep the voltage of every compartment.
            index: Input number of each of the ``B`` trials.
            g_dend: Voltage-independent excitatory conductance on each
                dendritic compartment, ``(n_steps, U, n_dend)``.
            g_nmda: NMDA-like conductance before the magnesium block,
                ``(n_steps, U, n_dend)``.
        """
        n_steps, B = I_ext.shape
        K, k0, cap = self._coupling()
        nd = len(cap) - 1
        U = inh_g.shape[1]
        if g_dend is None:
            g_dend = np.zeros((n_steps, U, 0))
            g_nmda = np.zeros((n_steps, U, 0))
        fired, V_rec = _euler_kernel(
            np.ascontiguousarray(K, dtype=np.float64),
            np.ascontiguousarray(k0, dtype=np.float64),
            np.ascontiguousarray(self.dt_ms / cap, dtype=np.float64),
            np.ascontiguousarray(g_E_soma * self.E_E + inh_g * self.E_I, dtype=np.float64),
            np.ascontiguousarray(g_E_soma + inh_g, dtype=np.float64),
            np.ascontiguousarray(I_ext, dtype=np.float64),
            np.ascontiguousarray(index, dtype=np.int64),
            np.ascontiguousarray(g_dend[:, :, :nd], dtype=np.float64),
            np.ascontiguousarray(g_nmda[:, :, :nd], dtype=np.float64),
            float(self.E_E),
            float(getattr(self, "mg_mM", 1.0) / 3.57),
            float(self.E_L),
            float(self.V_th),
            float(self.V_reset),
            int(round(self.t_ref_ms / self.dt_ms)),
            bool(record),
        )
        spike_steps = [np.flatnonzero(fired[:, b]) for b in range(B)]
        return spike_steps, (V_rec if record else None)


@njit(cache=True)
def _euler_kernel(K, k0, step, a_s, b_s, I_ext, index, g_dend, g_nmda, E_E, mg_c, E_L, V_th, V_reset,
                  ref_steps, record):  # pragma: no cover - compiled by numba
    """Compiled Euler loop shared by all spiking neurons.

    Soma current: V @ K + k0 + a_s - b_s * V_soma + I_ext, where a_s and
    b_s belong to the trial's input ``index[b]``.  Dendritic compartment
    j (1-based in V) also gets (g_dend + g_nmda * B(V)) * (E_E - V), with
    the magnesium block B(V) = 1 / (1 + mg_c * exp(-0.062 V)).
    """
    n_steps, B = I_ext.shape
    nc = K.shape[0]
    fired = np.zeros((n_steps, B), dtype=np.bool_)
    V_rec = np.empty((n_steps if record else 0, B, nc))
    I = np.empty(nc)
    for b in range(B):
        u = index[b]
        V = np.full(nc, E_L)
        ref_until = -1
        for n in range(n_steps):
            if record:
                for i in range(nc):
                    V_rec[n, b, i] = V[i]
            for i in range(nc):
                acc = k0[i]
                for j in range(nc):
                    acc += V[j] * K[j, i]
                I[i] = acc
            I[0] += a_s[n, u] - b_s[n, u] * V[0] + I_ext[n, b]
            for j in range(nc - 1):
                vd = V[j + 1]
                G = g_dend[n, u, j] + g_nmda[n, u, j] / (1.0 + mg_c * np.exp(-0.062 * vd))
                I[j + 1] += G * (E_E - vd)
            for i in range(nc):
                V[i] += step[i] * I[i]
            if ref_until >= n:
                V[0] = V_reset
            elif V[0] >= V_th:
                fired[n, b] = True
                V[0] = V_reset
                ref_until = n + ref_steps
    return fired, V_rec


class LIFNeuron(SpikingNeuron):
    """Point neuron: every excitatory synapse acts on the soma.

    Args:
        layout: Input channel organisation.
        w_E: Excitatory conductance added per input event (nS).
        **soma: Soma and synapse parameters of ``SpikingNeuron``.
    """

    def __init__(self, layout: InputLayout, *, w_E: float = 2.7, **soma):
        super().__init__(layout, **soma)
        self.w_E = w_E

    @property
    def n_targets(self) -> int:
        return 1

    def _exc_matrix(self) -> np.ndarray:
        return np.ones((self.layout.n_excitatory, 1))

    def _integrate(self, exc, inh_g, I_ext, record, index):
        g_E = self.w_E * _exp_filter(exc[:, :, 0], self.tau_E_ms, self.dt_ms)
        return self._loop(g_E, inh_g, I_ext, record, index)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class TwoLayerNeuron(SpikingNeuron):
    """Two-layer subunit neuron (Poirazi, Brannon and Mel 2003).

    Each input group is one subunit.  The subunit's input ``x`` is its
    events filtered by a decaying exponential (time constant
    ``tau_sub_ms``) and scaled by ``w_E``.  The subunit's output is an
    excitatory conductance on the soma:
    ``g_sub_max * (sigmoid((x - theta) / slope) - sigmoid(-theta / slope))``,
    which is zero for no input, grows faster than linearly for small input
    and saturates at ``g_sub_max`` for large input.

    Args:
        layout: Input channel organisation.
        w_E: Subunit input added per event (dimensionless).
        tau_sub_ms: Integration time of a subunit.
        theta: Subunit input at the sigmoid's midpoint.
        slope: Width of the sigmoid's rise.
        g_sub_max: Largest conductance one subunit can supply (nS).
        **soma: Soma and synapse parameters of ``SpikingNeuron``.
    """

    def __init__(
        self,
        layout: InputLayout,
        *,
        w_E: float = 1.0,
        tau_sub_ms: float = 10.0,
        theta: float = 3.0,
        slope: float = 1.0,
        g_sub_max: float = 6.5,
        **soma,
    ):
        super().__init__(layout, **soma)
        self.w_E, self.tau_sub_ms = w_E, tau_sub_ms
        self.theta, self.slope, self.g_sub_max = theta, slope, g_sub_max

    @property
    def n_targets(self) -> int:
        return self.layout.n_groups

    def _exc_matrix(self) -> np.ndarray:
        M = np.zeros((self.layout.n_excitatory, self.layout.n_groups))
        M[np.arange(self.layout.n_excitatory), self.layout.group_of_channel] = 1.0
        return M

    def subunit_output(self, x: np.ndarray) -> np.ndarray:
        """Conductance (nS) supplied by one subunit for subunit input ``x``."""
        base = _sigmoid(-self.theta / self.slope)
        return self.g_sub_max * (_sigmoid((x - self.theta) / self.slope) - base)

    def _integrate(self, exc, inh_g, I_ext, record, index):
        x = self.w_E * _exp_filter(exc, self.tau_sub_ms, self.dt_ms)
        g_E = self.subunit_output(x).sum(axis=2)
        return self._loop(g_E, inh_g, I_ext, record, index)


class BallAndStickNeuron(SpikingNeuron):
    """Soma plus an unbranched dendrite with NMDA-like synapses.

    Args:
        layout: Input channel organisation.
        placement: ``"clustered"`` (each group on one compartment) or
            ``"spread"`` (channel ``i`` on compartment ``i mod n_dend``).
        rewire_seed: Only for ``"spread"``: shuffle which compartment each
            synapse of a group sits on, within that group.  Each group keeps
            the same set of compartments (so its synapses stay on different
            compartments when they were before) and every compartment keeps
            the same number of synapses.  Because the inputs of one group are
            statistically interchangeable in the input family, a re-wired
            copy responds to the family like the original; it differs only
            in which particular input lands where.
        n_dend: Number of dendritic compartments (default: one per group).
        C_d: Capacitance of one dendritic compartment (pF).
        g_Ld: Leak conductance of one dendritic compartment (nS).
        g_ax: Axial conductance between neighbouring compartments,
            including soma to the first dendritic compartment (nS).
        w_A: Peak AMPA-like conductance per event (nS).
        w_N: Peak NMDA-like conductance per event (nS).
        tau_N_rise_ms, tau_N_decay_ms: NMDA-like rise and decay times.
        mg_mM: Magnesium concentration for the NMDA voltage dependence.
        **soma: Soma and synapse parameters of ``SpikingNeuron``.
    """

    def __init__(
        self,
        layout: InputLayout,
        *,
        placement: str = "clustered",
        rewire_seed: Optional[int] = None,
        n_dend: Optional[int] = None,
        C_d: float = 30.0,
        g_Ld: float = 1.5,
        g_ax: float = 15.0,
        w_A: float = 2.2,
        w_N: float = 2.2,
        tau_N_rise_ms: float = 2.0,
        tau_N_decay_ms: float = 50.0,
        mg_mM: float = 1.0,
        **soma,
    ):
        super().__init__(layout, **soma)
        if placement not in ("clustered", "spread"):
            raise ValueError(f"placement must be 'clustered' or 'spread', got {placement!r}.")
        if rewire_seed is not None and placement != "spread":
            raise ValueError("rewire_seed applies only to placement='spread'.")
        self.placement = placement
        self.rewire_seed = rewire_seed
        self.n_dend = layout.n_groups if n_dend is None else n_dend
        self.C_d, self.g_Ld, self.g_ax = C_d, g_Ld, g_ax
        self.w_A, self.w_N = w_A, w_N
        self.tau_N_rise_ms, self.tau_N_decay_ms, self.mg_mM = tau_N_rise_ms, tau_N_decay_ms, mg_mM
        self.n_compartments = 1 + self.n_dend
        self.compartment_names = ["soma"] + [f"dend{i}" for i in range(self.n_dend)]

    @property
    def compartment_of_channel(self) -> np.ndarray:
        """Dendritic compartment (0 = nearest the soma) of each excitatory channel."""
        lay = self.layout
        if self.placement == "clustered":
            return lay.group_of_channel * self.n_dend // lay.n_groups
        comp = np.arange(lay.n_excitatory) % self.n_dend
        if self.rewire_seed is not None:
            rng = np.random.default_rng(self.rewire_seed)
            for g in range(lay.n_groups):
                block = slice(g * lay.synapses_per_group, (g + 1) * lay.synapses_per_group)
                comp[block] = rng.permutation(comp[block])
        return comp

    def synapses_per_compartment(self) -> np.ndarray:
        return np.bincount(self.compartment_of_channel, minlength=self.n_dend)

    @property
    def n_targets(self) -> int:
        return self.n_dend

    def _exc_matrix(self) -> np.ndarray:
        M = np.zeros((self.layout.n_excitatory, self.n_dend))
        M[np.arange(self.layout.n_excitatory), self.compartment_of_channel] = 1.0
        return M

    def mg_block(self, V: np.ndarray) -> np.ndarray:
        """Fraction of NMDA conductance not blocked by magnesium (Jahr and Stevens 1990)."""
        return 1.0 / (1.0 + (self.mg_mM / 3.57) * np.exp(-0.062 * V))

    def _coupling(self):
        nd = self.n_dend
        nc = 1 + nd
        K = np.zeros((nc, nc))
        K[0, 0] = -self.g_L
        K[np.arange(1, nc), np.arange(1, nc)] = -self.g_Ld
        for i in range(nc - 1):  # axial link between compartment i and i + 1
            K[i, i] -= self.g_ax
            K[i + 1, i + 1] -= self.g_ax
            K[i, i + 1] += self.g_ax
            K[i + 1, i] += self.g_ax
        k0 = np.array([self.g_L * self.E_L] + [self.g_Ld * self.E_L] * nd)
        cap = np.array([self.C] + [self.C_d] * nd)
        return K, k0, cap

    def _integrate(self, exc, inh_g, I_ext, record, index):
        dt = self.dt_ms
        g_A = self.w_A * _exp_filter(exc, self.tau_E_ms, dt)
        tr, td = self.tau_N_rise_ms, self.tau_N_decay_ms
        t_peak = tr * td / (td - tr) * np.log(td / tr)
        norm = 1.0 / (np.exp(-t_peak / td) - np.exp(-t_peak / tr))
        g_N = self.w_N * norm * (_exp_filter(exc, td, dt) - _exp_filter(exc, tr, dt))
        zeros = np.zeros(inh_g.shape)
        return self._loop(zeros, inh_g, I_ext, record, index, g_dend=g_A, g_nmda=g_N)
