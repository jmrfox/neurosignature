# %% [markdown]
# # Gate A: does the version 2 signature tell the test neurons apart?
#
# **Question.** Version 2 of neurosignature describes a neuron by how its
# *spike output* responds to families of structured inputs, and compares
# neurons by running them on *identical frozen inputs* (the same random
# input, drawn once and replayed to every neuron). Gate A asks whether this
# separates three small test neurons whose differences we know in advance,
# and in particular whether it tells *clustered* from *spread* synaptic
# input, which the classical baseline cannot.
#
# **The baseline** is three measurements made by injecting current into
# the cell body (soma): the f–I curve (firing rate for each injected
# current), the input resistance (voltage change per unit of injected
# current) and the membrane time constant (how quickly the voltage settles
# after a current step).
#
# **The test neurons.** All share one soma, a leaky integrate-and-fire
# unit (its voltage leaks back to rest and it fires a spike, then resets,
# when the voltage reaches a threshold).
#
# 1. `point`: every excitatory synapse acts directly on the soma.
# 2. `two_layer`: synapses are grouped into dendritic subunits; each subunit
#    passes its summed input through an S-shaped function before the soma
#    adds the subunits (Poirazi, Brannon and Mel 2003).
# 3. `bs_clustered` and `bs_spread`: a ball-and-stick neuron (soma plus one
#    dendritic cable in 8 compartments) whose synapses have an NMDA-like
#    current, which is blocked by magnesium at rest and unblocks when the
#    local dendrite is depolarised. In `bs_clustered` the 8 synapses of each
#    input group sit on one compartment; in `bs_spread` they sit on 8
#    different compartments. Both put exactly 8 synapses on every
#    compartment, so they are the same cell with different wiring.
#
# **The input family.** 64 excitatory inputs in 8 groups of 8, plus 16
# inhibitory inputs on the soma. Each excitatory input fires at 10 events
# per second on average at every point of the family. Two axes are varied:
#
# * *clustering* (0 to 1): time is cut into 50 ms windows; in each window
#   one randomly chosen group receives a share of the drive that grows with
#   clustering. At 1 all excitatory events of a window go to one group.
# * *synchrony* (0 or 0.5): the share of each input's events that are
#   copies of an event train shared within its group.
#
# The inhibitory event rate is 0.25 times the excitatory event rate.

# %% [markdown]
# ## What we expect, stated before looking at the results
#
# These follow from how the neurons are built:
#
# * **E1 (baseline).** The baseline separates {`point`, `two_layer`} from
#   {`bs_clustered`, `bs_spread`}, because the dendrite changes the soma's
#   passive properties. It cannot separate `point` from `two_layer`, nor
#   `bs_clustered` from `bs_spread`: within each pair the response to
#   somatic current is identical by construction.
# * **E2 (response to clustering).** `point` and `bs_spread` fire at about
#   the same rate at every clustering level. `two_layer` and `bs_clustered`
#   fire more as clustering grows.
# * **E3 (Gate A).** The signature separates all six pairs, including the
#   two pairs the baseline cannot separate.
# * **E4 (control).** The firing rate on the reference input alone (no
#   clustering, no synchrony) does not separate the neurons, because every
#   neuron is calibrated to fire at 10 spikes per second there. So any
#   separation must come from the structure of the input family.
# * **E5 (paired distance).** The distance between `bs_clustered` and
#   `bs_spread` on the same inputs is close to the noise floor at
#   clustering 0 and grows with clustering.

# %%
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neurosignature.experiments.gate_a import GateAConfig, run_gate_a
from neurosignature.inputs import StructuredInputFamily

FIG_DIR = Path("../docs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
COLORS = {"point": "#4C72B0", "two_layer": "#DD8452", "bs_clustered": "#55A868", "bs_spread": "#C44E52"}

# %% [markdown]
# ## Run the experiment
#
# Each neuron's synaptic strength is first calibrated so that it fires at
# 10 spikes per second on the reference input. The two ball-and-stick
# variants share one strength. Then every neuron is run on 10 family points
# x 6 frozen inputs x 4 noise repeats of 4 seconds each. The noise is a
# small random current in the soma with its own seed; the same noise seeds
# are used for every neuron.

# %%
cfg = GateAConfig()
t0 = time.time()
res = run_gate_a(cfg, verbose=True)
print(f"Finished in {time.time() - t0:.0f} s")
names = res.names
points = res.run.points
print("Calibrated synaptic scales:", {k: round(v, 3) for k, v in res.scales.items()})

# %% [markdown]
# ## What the inputs and outputs look like
#
# One frozen input at clustering 0 and at clustering 1, with each neuron's
# spikes on it. For the ball-and-stick neurons the voltage of the soma and
# of the compartment receiving the focus group is shown too: voltage is
# kept only to explain what the spikes do.

# %%
family = StructuredInputFamily(cfg.layout, duration_ms=cfg.duration_ms)
window = (1000.0, 1600.0)
fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1.2, 1.5, 1.5]})
for col, c in enumerate([0.0, 1.0]):
    point = {**cfg.reference, "clustering": c}
    inp = family.realize(point, seed=0)
    ax = axes[0, col]
    for ch in range(cfg.layout.n_excitatory):
        t = np.asarray(inp[ch].index) * 1000
        t = t[(t >= window[0]) & (t < window[1])]
        g = ch // cfg.layout.synapses_per_group
        ax.vlines(t, ch, ch + 0.8, color=plt.cm.tab10(g % 10), lw=0.8)
    ax.set_ylabel("input channel\n(colour = group)")
    ax.set_title(f"clustering = {c:g}")
    ax = axes[1, col]
    for k, name in enumerate(names):
        r = res.systems[name].run(inp, seed=1, record_voltage=name.startswith("bs"))
        t = r.spike_times_ms
        t = t[(t >= window[0]) & (t < window[1])]
        ax.vlines(t, k, k + 0.8, color=COLORS[name], lw=1.5)
        if name.startswith("bs"):
            v = np.asarray(r.voltage)
            tt = np.arange(v.shape[0]) * res.systems[name].dt_ms
            sel = (tt >= window[0]) & (tt < window[1])
            row = 2 if name == "bs_clustered" else 3
            axes[row, col].plot(tt[sel], v[sel, 0], color="k", lw=0.8, label="soma")
            axes[row, col].plot(tt[sel], v[sel, 1:].max(axis=1), color=COLORS[name], lw=0.8,
                                label="most depolarised dendritic compartment")
            axes[row, col].set_ylabel(f"{name}\nvoltage (mV)")
    ax.set_yticks(np.arange(len(names)) + 0.4)
    ax.set_yticklabels(names)
axes[2, 0].legend(loc="upper left", fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("time (ms)")
fig.tight_layout()
fig.savefig(FIG_DIR / "gate_a_example.png", dpi=120)
plt.show()

# %% [markdown]
# ## E1: the baseline

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for name in names:
    b = res.baselines[name]
    m, s = b.rates_hz.mean(0), b.rates_hz.std(0)
    axes[0].errorbar(b.currents_pA, m, yerr=s, color=COLORS[name], marker="o", label=name, capsize=3)
axes[0].set_xlabel("injected current (pA)")
axes[0].set_ylabel("firing rate (Hz)")
axes[0].set_title("f–I curve")
axes[0].legend(fontsize=8)
for ax, attr, label in [(axes[1], "input_resistance_MOhm", "input resistance (MΩ)"),
                        (axes[2], "tau_ms", "membrane time constant (ms)")]:
    vals = [getattr(res.baselines[n], attr) for n in names]
    ax.boxplot(vals, tick_labels=names)
    ax.set_ylabel(label)
    ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(FIG_DIR / "gate_a_baseline.png", dpi=120)
plt.show()
for name in names:
    b = res.baselines[name]
    print(f"{name:>13}: input resistance {b.input_resistance_MOhm.mean():6.1f} MOhm, "
          f"time constant {b.tau_ms.mean():5.1f} ms, rate at 300 pA {b.rates_hz[:, 2].mean():5.1f} Hz")

# %% [markdown]
# ## E2: response surface over the input family
#
# Left and middle: firing rate against clustering, without and with
# synchrony. Right: timing reliability (the Schreiber reliability: how
# similar the spike trains are across noise repeats of the same frozen
# input, after smoothing each spike with a 3 ms Gaussian; 1 means the same
# spike times every time).

# %%
clust = np.array(cfg.clustering)
sync = np.array([p["synchrony"] for p in points])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for k, name in enumerate(names):
    for ax, s_val in [(axes[0], 0.0), (axes[1], 0.5)]:
        sel = sync == s_val
        ax.plot(clust, res.rates_hz[k, sel], marker="o", color=COLORS[name], label=name)
    axes[2].plot(clust, res.reliability[k, sync == 0.0], marker="o", color=COLORS[name], label=name)
axes[0].set_title("rate, synchrony 0")
axes[1].set_title("rate, synchrony 0.5")
axes[2].set_title("timing reliability, synchrony 0")
for ax in axes:
    ax.set_xlabel("clustering")
axes[0].set_ylabel("firing rate (Hz)")
axes[2].set_ylabel("Schreiber reliability")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "gate_a_response_surface.png", dpi=120)
plt.show()
print("Firing rate (Hz); columns are (clustering, synchrony):")
print([(p["clustering"], p["synchrony"]) for p in points])
for k, name in enumerate(names):
    print(f"{name:>13}", res.rates_hz[k])

# %% [markdown]
# ## E3 and E4: separation against the baseline
#
# For every pair of neurons, a simple linear classifier (penalised logistic
# regression) learns to say which neuron produced a row, and is tested on
# rows it did not learn from. Accuracy 0.5 is chance.
#
# * **Rows.** Each signature row is one trial: one frozen input and one
#   noise repeat, holding the firing rate at all 10 family points (24 rows
#   per neuron: 6 inputs x 4 repeats). Each baseline row is one repeat of
#   the baseline measurements with its own noise seed (24 per neuron). Row
#   k of one neuron and row k of the other were made with the same frozen
#   input and the same noise seed, so the rows come in matched pairs.
# * **Testing on new inputs.** All rows that share a frozen input are held
#   out together, one input at a time (6 rounds), so the classifier is
#   always tested on an input it has never seen. Baseline rows have no
#   input; they are held out in 6 rounds of 4 matched pairs.
# * **p-value.** The two neurons' labels are swapped at random within each
#   matched pair, 999 times, and the p-value is the share of swaps (counting
#   the real labels once) that score at least as well. The smallest
#   possible value is 1/1000 = 0.001.
# * **Identical neurons score exactly 0.5.** Within each designed pair the
#   baseline rows of the two neurons are exact copies of each other, row by
#   row, because they use the same noise seeds. A matched pair is always
#   held out together, so the classifier sees two identical rows and gives
#   both the same answer: one is right and one is wrong. (In the first
#   version of this notebook rows were split at random; a row's exact copy
#   then usually sat in the training data with the other label, which
#   pushed the accuracy below 0.5.)
# * **Many tests.** The main table below makes 12 tests (6 pairs, each with
#   the signature and with the baseline); the two control tables make 24
#   more. A Bonferroni correction (dividing the 0.05 threshold by the number
#   of tests) gives 0.05 / 12 = 0.0042 for the main table and
#   0.05 / 36 = 0.0014 for all three tables together. The cell below prints
#   which results survive.

# %%
def show(table, title):
    print(title)
    print(f"{'pair':>30}  {'baseline acc (p)':>18}  {'signature acc (p)':>18}  verdict")
    for r in table:
        pair = f"{r['a']} vs {r['b']}"
        print(f"{pair:>30}  {r['baseline_accuracy']:.2f} ({r['baseline_p']:.3f}){'':5}"
              f"  {r['signature_accuracy']:.2f} ({r['signature_p']:.3f}){'':5}  {r['verdict']}")
    print()


show(res.separation_signature, "Signature = firing rate at all 10 family points")
show(res.separation_reference_only, "Control: 'signature' = firing rate on the reference input only")
show(res.separation_rate_and_passive,
     "Signature against a stronger baseline (baseline + rate on the reference input)")

tables = [res.separation_signature, res.separation_reference_only, res.separation_rate_and_passive]
all_p = [(r["a"], r["b"], kind, r[f"{kind}_p"], k) for k, t in enumerate(tables) for r in t
         for kind in ("signature", "baseline")]
for label, n_tests, subset in [("main table", 12, [x for x in all_p if x[4] == 0]),
                               ("all three tables", 36, all_p)]:
    threshold = 0.05 / n_tests
    survive = [x for x in subset if x[3] < threshold]
    print(f"Bonferroni over the {label}: threshold {threshold:.4f}; "
          f"{len(survive)} of {len(subset)} tests are below it.")
print("Main-table tests below the corrected threshold:")
for a, b, kind, p_val, k in all_p:
    if k == 0 and p_val < 0.05 / 12:
        print(f"  {a} vs {b} ({kind}): p = {p_val:.3f}")

# %% [markdown]
# ## E5: paired spike-train distances
#
# The van Rossum distance (each spike train smoothed with a decaying
# exponential of 10 ms; the distance is the size of the difference) is
# computed between two neurons on the *same* frozen input, using different
# noise repeats. Its *noise floor* is the distance between two noise
# repeats of the same neuron. The *excess distance* of a pair is its
# distance minus the mean of the two noise floors; an exact copy of a
# neuron would have excess distance 0.

# %%
vr = res.van_rossum
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
im = axes[0].imshow(vr["mean"], cmap="viridis")
for a in range(len(names)):
    for b in range(len(names)):
        axes[0].text(b, a, f"{vr['mean'][a, b]:.2f}\n±{vr['sem'][a, b]:.2f}",
                     ha="center", va="center", color="w", fontsize=8)
axes[0].set_xticks(range(len(names)), names, rotation=20)
axes[0].set_yticks(range(len(names)), names)
axes[0].set_title("excess van Rossum distance (mean ± s.e.m.)")
fig.colorbar(im, ax=axes[0])
cells = vr["cells"]  # (S, S, P, I)
ib, isp = names.index("bs_clustered"), names.index("bs_spread")
ip, it = names.index("point"), names.index("two_layer")
for (a, b, lab, col) in [(ib, isp, "bs_clustered vs bs_spread", COLORS["bs_clustered"]),
                         (ip, it, "point vs two_layer", COLORS["two_layer"])]:
    vals = cells[a, b][sync == 0.0]  # (clustering, inputs)
    axes[1].errorbar(clust, vals.mean(1), yerr=vals.std(1, ddof=1) / np.sqrt(vals.shape[1]),
                     marker="o", color=col, label=lab, capsize=3)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xlabel("clustering (synchrony 0)")
axes[1].set_ylabel("excess van Rossum distance")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "gate_a_distances.png", dpi=120)
plt.show()
vals = cells[ib, isp][sync == 0.0]
for c, v in zip(clust, vals):
    print(f"bs_clustered vs bs_spread, clustering {c:4.2f}: excess {v.mean():5.2f} ± "
          f"{v.std(ddof=1) / np.sqrt(v.size):4.2f}")

# %% [markdown]
# ## Cross-prediction by a fitted Poisson GLM
#
# For each neuron a Poisson generalised linear model (GLM: the expected
# spike count per millisecond is the exponential of a weighted sum of the
# recent input of each group, the recent inhibitory input and the neuron's
# own recent spikes) is fitted on 4 of the 6 frozen inputs and tested on
# the other 2. Entry (row a, column b) is how well neuron a's model
# predicts neuron b's held-out spikes, in bits per spike above a model that
# fires at a constant rate. A neuron is told apart from another if its own
# model predicts it clearly better than the other neuron's model does.

# %%
G = res.glm_scores
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(np.clip(G, -4, None), cmap="magma")
for a in range(len(names)):
    for b in range(len(names)):
        ax.text(b, a, f"{G[a, b]:.2f}", ha="center", va="center", color="w" if G[a, b] < 1 else "k")
ax.set_xticks(range(len(names)), names, rotation=20)
ax.set_yticks(range(len(names)), names)
ax.set_xlabel("spikes of neuron")
ax.set_ylabel("model fitted to neuron")
ax.set_title("GLM cross-prediction (bits per spike)")
fig.colorbar(im, ax=ax, label="clipped at -4")
fig.tight_layout()
fig.savefig(FIG_DIR / "gate_a_glm.png", dpi=120)
plt.show()
own_best = all(np.argmax(G[:, b]) == b for b in range(len(names)))
print("Each neuron is predicted best by its own model:", own_best)
print(G)

# %% [markdown]
# ### Control for E5: the same cell with its inputs re-wired
#
# The noise floor above only measures the neuron's own noise. Two neurons
# that respond to the input family in the same way, but connect each input
# channel to a different place, still produce different spike times on one
# frozen input, simply because a given input event lands somewhere else.
# To measure how much of the excess distance comes from that alone,
# `bs_spread` is compared with 4 re-wired copies of itself. In each copy the
# 8 synapses of every group are shuffled among that group's 8 compartments,
# so every group still has one synapse on each compartment and every
# compartment still has 8 synapses. Because the 8 inputs of a group are
# interchangeable in the input family, such a copy is expected to respond
# to the family like `bs_spread` on average over inputs; on any one frozen
# input it can differ, because particular events land elsewhere. The
# classification test at the end of the cell checks how close the copies
# are. (The first version of this control shuffled synapses with no
# constraint, which could put up to 3 synapses of one group on the same
# compartment, a small amount of clustering. An independent review showed
# that one such shuffle was then told apart from `bs_spread`.)

# %%
from neurosignature.experiments import run_paired, separability
from neurosignature.systems import BallAndStickNeuron

spread = res.systems["bs_spread"]
rewire_seeds = [0, 1, 2, 3]
control_systems = {"bs_spread": spread, "bs_clustered": res.systems["bs_clustered"]}
for k in rewire_seeds:
    copy = BallAndStickNeuron(cfg.layout, placement="spread", rewire_seed=k,
                              w_A=spread.w_A, w_N=spread.w_N, noise_pA=cfg.noise_pA)
    comp = copy.compartment_of_channel.reshape(cfg.n_groups, cfg.synapses_per_group)
    assert all(len(set(row)) == cfg.synapses_per_group for row in comp)
    control_systems[f"rewired_{k}"] = copy
ctrl = run_paired(control_systems, family, points, input_seeds=res.run.input_seeds,
                  n_noise=cfg.n_noise, noise_seed=cfg.seed + 10_000)
cn = ctrl.names
ex = ctrl.excess_distance("van_rossum", tau_ms=cfg.van_rossum_tau_ms)["cells"]  # (S, S, P, I)
s0 = sync == 0.0
cl = ex[0, 1][s0]  # spread vs clustered, (clustering, inputs)
rw_each = np.stack([ex[0, cn.index(f"rewired_{k}")][s0] for k in rewire_seeds])  # (copies, clust, inputs)
rw = rw_each.mean(axis=0)  # floor: average over the re-wired copies, per input

fig, ax = plt.subplots(figsize=(6, 3.8))
for vals, lab, col in [(cl, "bs_spread vs bs_clustered", COLORS["bs_clustered"]),
                       (rw, "bs_spread vs re-wired copies (mean of 4)", "grey")]:
    ax.errorbar(clust, vals.mean(1), yerr=vals.std(1, ddof=1) / np.sqrt(vals.shape[1]),
                marker="o", color=col, label=lab, capsize=3)
for k in range(len(rewire_seeds)):
    ax.plot(clust, rw_each[k].mean(1), color="grey", lw=0.6, alpha=0.6)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("clustering (synchrony 0)")
ax.set_ylabel("excess van Rossum distance")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "gate_a_rewired_control.png", dpi=120)
plt.show()
for j, c in enumerate(clust):
    a_, b_ = cl[j], rw[j]
    print(f"clustering {c:4.2f}: vs clustered {a_.mean():5.2f} ± {a_.std(ddof=1) / np.sqrt(a_.size):4.2f}   "
          f"vs re-wired (mean of 4) {b_.mean():5.2f} ± {b_.std(ddof=1) / np.sqrt(b_.size):4.2f}   "
          f"(single copies {rw_each[:, j].mean(1).min():4.2f} to {rw_each[:, j].mean(1).max():4.2f})")

print()
print("Firing rate at clustering 0 -> 1, synchrony 0 (Hz):")
rates_c = ctrl.rates_hz()
for k, name in enumerate(cn):
    print(f"  {name:>13}: {rates_c[k, s0][0]:5.1f} -> {rates_c[k, s0][-1]:5.1f}")

print()
print("Classification against bs_spread (firing rates at all 10 points, inputs held out, 999 swaps):")
groups = np.repeat(np.arange(cfg.n_inputs), cfg.n_noise)
for name in cn[1:]:
    r = separability(ctrl.signature_features("bs_spread"), ctrl.signature_features(name),
                     groups=groups, n_permutations=cfg.n_permutations, seed=cfg.seed)
    print(f"  bs_spread vs {name:>13}: accuracy {r['accuracy']:.2f}, p = {r['p_value']:.3f}")

# %% [markdown]
# ## Gate A result
#
# **Gate A passes.** The version 2 signature separates all four test
# systems, including the two pairs that the baseline cannot separate. In
# particular it tells clustered from spread synaptic input, where the f–I
# curve, input resistance and membrane time constant are identical by
# construction. This is a check on neurons built to differ in exactly this
# way, so passing shows the method can see such a difference; it does not
# yet show that the difference is large enough to see in the owl neuron.
#
# Expectation by expectation (all numbers are from the run above, which is
# fully determined by its seeds):
#
# * **E1 holds.** The baseline separates {`point`, `two_layer`} from
#   {`bs_clustered`, `bs_spread`} perfectly (accuracy 1.00, p = 0.001): the
#   dendrite lowers the input resistance from about 102 to 73 MΩ and the
#   rate at 300 pA from about 63 to 27 Hz. Within each designed pair the
#   two neurons' baseline rows are exact copies of each other, and the
#   classifier scores exactly chance (accuracy 0.50, p = 1.000).
# * **E2 holds.** From clustering 0 to 1 (synchrony 0), `point` goes from
#   9.8 to 9.4 Hz and `bs_spread` from 10.1 to 9.4 Hz, while `two_layer`
#   rises from 9.7 to 55.1 Hz and `bs_clustered` from 9.2 to 17.8 Hz. The
#   clustered ball-and-stick also becomes much more reliable in its spike
#   timing (Schreiber reliability about 0.45 to 0.84, read from the figure),
#   while the spread one stays near 0.42. Timing reliability is therefore a
#   second signature of sensitivity to clustering.
# * **E3 holds, and survives a correction for multiple tests.** The
#   classifier is always tested on a frozen input it never saw in training,
#   and the p-values come from 999 label swaps within matched pairs. The
#   rate-based signature separates every pair with p = 0.001, the smallest
#   possible value. For the two pairs the baseline cannot separate,
#   `point` versus `two_layer` reaches accuracy 1.00 and `bs_clustered`
#   versus `bs_spread` reaches 0.83. Both stay below the Bonferroni
#   threshold of 0.0042 for the 12 tests of the main table, and below
#   0.0014 for all 36 tests of the three tables. Each classified trial is
#   one frozen input and one noise repeat, run for 4 seconds at each of the
#   10 family points (40 seconds of simulated time); longer or pooled
#   trials were not tested. Adding the reference-input firing rate to the
#   baseline does not change which pairs the signature separates; the
#   stronger baseline itself weakly separates `bs_clustered` from
#   `bs_spread` (accuracy 0.62, p = 0.021), which does not survive the
#   correction.
# * **E4 holds.** The firing rate on the reference input alone separates
#   none of the pairs (accuracies 0.44 to 0.62, p ≥ 0.08), so the
#   separation comes from the structure of the input family and not from
#   different overall excitability.
# * **E5 holds only in part.** The paired distance between `bs_clustered`
#   and `bs_spread` grows with clustering, from 1.15 ± 0.07 at clustering 0
#   to 4.12 ± 0.50 at clustering 1 (mean ± standard error over the 6
#   frozen inputs). But it is not at the noise floor at clustering 0, as
#   expected. The control shows why: 4 re-wired copies of `bs_spread`, in
#   which each group still has one synapse on each compartment, are on
#   average just as far from `bs_spread` at clustering 0 (1.19 ± 0.06) and
#   stay between 1.11 and 1.20 at every clustering level (single copies
#   1.01 to 1.34). On one frozen input, any change in which channel lands
#   where changes the spike times. So the right floor for paired distances
#   is a re-wired copy, not a second noise repeat. This floor was chosen
#   after E5 failed, so it is a lesson for the next experiment rather than
#   a pre-stated test. Above it, clustered versus spread is clearly
#   separated from clustering 0.5 on (2.72 ± 0.36 against 1.11 ± 0.05 at
#   clustering 0.5; 4.12 ± 0.50 against 1.17 ± 0.08 at 1).
#   The re-wired copies are close to `bs_spread`, but not identical in how
#   they respond to the family: their rates at clustering 0 are 8.1 to
#   9.4 Hz against 10.1 Hz, and when the rate-based classifier is applied,
#   three copies score exactly chance (accuracy 0.50, p ≥ 0.57) while one
#   scores 0.67 (p = 0.012). That one is below 0.05 but not below the
#   Bonferroni threshold for 5 comparisons (0.01). For comparison,
#   `bs_clustered` scores 0.83 (p = 0.001) in the same test.
# * **GLM cross-prediction agrees.** Every neuron's held-out spikes are
#   predicted best by its own model (for example `bs_clustered`: 2.31 bits
#   per spike by its own model against −1.56 by the `bs_spread` model).
#
# **Limits of this result.** Each limit applies to the statement it is
# attached to above, and these apply to the whole result:
#
# * The test neurons are small and their parameters were chosen by hand.
#   At the calibrated strength the ball-and-stick dendrite sits at about
#   −10 to −20 mV even without clustering (see the voltage traces), which is
#   a strongly NMDA-driven regime. How the clustered–spread difference
#   changes with a weaker NMDA current was not tested.
# * The classification uses firing rates only. Timing reliability and the
#   paired distances also separate the neurons, but they were not added to
#   the classifier, so the reported accuracies are conservative.
# * One input family with two axes (clustering and synchrony) and one
#   excitation-to-inhibition ratio was tested.
