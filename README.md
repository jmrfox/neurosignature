# Neurosignature

A framework for **functional system identification of dynamical neural operators**.

neurosignature compares dynamical systems, such as model neurons, by what they compute. Every system receives the same frozen inputs drawn from a family of structured random inputs, and the systems are compared by their spike outputs: how the output changes across the family, how far apart the spike trains of two systems are on the same input, and how well a simple fitted model of one system predicts another. Every result is checked against a simple baseline (firing-rate versus current curve, input resistance and membrane time constant). The long-term target is the owl's space-specific neurons and the question of whether their toric spines change what they compute.

## Overview

The central question: *can neurons be compared by what they compute, rather than only by their shape?*

Version 2 answers it with **spike outputs on identical frozen inputs**:

```
input family (axes: rate, clustering, synchrony, E/I ratio)
  -> frozen input realisations (one seed = one input, replayed to every system)
  -> each system's spike trains (several noise repeats per input)
  -> signature: response surface over the family, spike-train distances,
     cross-prediction by fitted Poisson GLMs
  -> must separate systems beyond the baseline
     (f-I curve, input resistance, membrane time constant)
```

* **Input families** (`neurosignature.inputs.StructuredInputFamily`): random input spike trains whose statistics are set by named axes. The mean excitatory rate never changes with the other axes, so the total drive is the same everywhere in the family.
* **Systems** (`neurosignature.systems`): anything with `run(inputs, seed=...)` returning a `SimulationResult` (spikes as a pynapple `TsGroup`, voltage optional). Included are three spiking test neurons with differences known by design (`LIFNeuron`, `TwoLayerNeuron`, `BallAndStickNeuron` with clustered or spread synapses) and the older `ContinuousTimeRNN`, a fast voltage-only test system.
* **Paired comparison** (`neurosignature.experiments.run_paired`): every system on the same frozen inputs and noise seeds. Gives firing rates, Schreiber reliability, and van Rossum or Schreiber distances above the noise floor.
* **Fitted model** (`neurosignature.models.PoissonGLM`): a Poisson generalised linear model of each system, and cross-prediction between systems in bits per spike.
* **Baseline** (`neurosignature.baseline.measure_baseline`): f-I curve, input resistance and membrane time constant by somatic current injection.
* **Separation test** (`neurosignature.experiments.compare_to_baseline`): cross-validated classification with a permutation test, for signature features and for baseline features. The classifier is always tested on frozen inputs it did not see in training, and the permutation test swaps the two systems' labels within matched pairs of trials (999 swaps by default).

## Quick Start

```python
from neurosignature.inputs import InputLayout, StructuredInputFamily
from neurosignature.systems import LIFNeuron, BallAndStickNeuron
from neurosignature.experiments import run_paired
from neurosignature.baseline import measure_baseline

layout = InputLayout(n_groups=8, synapses_per_group=8, n_inhibitory=16)
family = StructuredInputFamily(layout, duration_ms=2000.0)
points = StructuredInputFamily.grid(clustering=[0.0, 1.0], ei_ratio=[0.25])

systems = {
    "point": LIFNeuron(layout),
    "clustered": BallAndStickNeuron(layout, placement="clustered"),
    "spread": BallAndStickNeuron(layout, placement="spread"),
}
run = run_paired(systems, family, points, input_seeds=[0, 1], n_noise=3)
print(run.rates_hz())                     # (systems, points)
print(run.excess_distance("van_rossum", tau_ms=10.0)["mean"])
print(measure_baseline(systems["point"], n_repeats=2).features())
```

The full Gate A experiment is `neurosignature.experiments.gate_a.run_gate_a`; the notebook `notebooks/gate_a.ipynb` (paired with `notebooks/gate_a.py` by jupytext) runs it and shows the result.

The older voltage-descriptor pipeline (`Experiment`, `SystemComparator`, `VectorDescriptor`) is still available; see `notebooks/simple_comparison.py`.

## Architecture

```
neurosignature/
├── inputs/        families.py (input families), filtering.py (binning, alpha-kernel filtering),
│                  poisson_generator.py, input_generator.py, synaptic_kernel.py
├── systems/       spiking.py (test neurons), recurrent_system.py (CTRNN), system_generator.py
├── metrics/       spike_trains.py (van Rossum, Schreiber), distances.py (descriptor distances)
├── models/        glm.py (Poisson GLM, cross-prediction)
├── baseline.py    f-I curve, input resistance, membrane time constant
├── experiments/   paired.py, separation.py, calibration.py, gate_a.py,
│                  experiment.py, compare_systems.py, sweep_parameters.py
├── summaries/     scalar and vector descriptors of voltage traces
└── visualization/ plotting and embeddings
```

Research notes live in `docs/research/` (start with `literature-check.html`).

## Installation and testing

```bash
uv sync --extra viz          # matplotlib etc. for the notebooks
uv run pytest
uv run --extra viz jupytext --sync notebooks/gate_a.py
```

The spiking neurons' time-step loop is compiled with numba, so the first run of a session spends a few seconds compiling it.

## The recurrent test system (CTRNN)

$$\frac{dh}{dt} = -\Lambda h + g \, W_{\text{prop}} \, \phi\!\left(W_{\text{int}} \, h\right) + W_u \, u, \qquad v(t) = V_{\text{rest}} + \eta(W_o \, h)$$

A passive, voltage-only operator kept as a fast test system. Its input events are filtered with an alpha-shaped synaptic kernel, one convolution per channel.

## License

<!-- TODO: Add license -->
