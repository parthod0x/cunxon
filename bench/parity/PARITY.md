# cuNxon ↔ MultiNeuraxon2.py parity — methodology and candidate divergences

This directory holds a **differential study** of the cuNxon CUDA engine against the
reference Python implementation `MultiNeuraxon2.py` (the Neuraxon v2.0 blueprint by
D. Vivancos & J. Sanchez). Goal: verify the CUDA port is numerically faithful to the
reference, and catalogue where it is not.

> **Status: candidate findings.** The divergences below are confirmed by source reading
> and by an independent CPU re-derivation of the arithmetic (`formula_diff.cu` reproduces
> the same gaps in compiled device code). They are presented as *candidates for upstream
> review* — some apparent deviations in this engine are deliberate and commented (see F6),
> so these are offered as questions/observations, not unilateral assertions of "bug".

## Why bit-exact whole-network parity is infeasible (and what we test instead)

A full cuNxon-vs-Python run cannot be made bit-identical, because the two draw from
different RNG families at several unavoidable points:

1. **Watts–Strogatz topology** — `ws_beta>0` rewiring uses `random` (Python) vs the engine's
   seeding. (Removable only by `ws_beta=0`.)
2. **Per-synapse `is_silent` (p=0.1) and `is_modulatory` (p=0.2)** — hardcoded `random()` draws
   with **no disable knob**; any network *with synapses* is therefore non-deterministic across
   RNG families.
3. **Spontaneous firing** — `spont_rate = spontaneous_firing_rate + 0.3·α2_activation`, and α2 is
   a sigmoid that is **never zero**, so a residual spontaneous `random()` fires regardless of
   settings. No disable knob.
4. Synapse weight init is `uniform(min,max)` (removable: set `min==max`).

cuNxon also compounds this with floating-point `atomicAdd` (non-associative), so it is not even
run-to-run reproducible against itself.

**Therefore** parity is tested at the **formula level**: `formula_diff.cu` runs, side by side in
compiled device code, the cuNxon-kernel formula and the reference formula for each deterministic
sub-op on an identical controlled input, isolating the arithmetic from all nondeterminism.

## Build & run (Colab T4 = `sm_75`; use your GPU's arch otherwise)

```
nvcc -std=c++14 -arch=sm_75 formula_diff.cu -o formula_diff && ./formula_diff
```

No cuNxon library, cuRAND, or network needed — it is fully self-contained.

## Candidate divergences (cuNxon vs reference)

| ID | Where (cuNxon) | cuNxon | reference (MultiNeuraxon2.py) | confidence |
|----|----------------|--------|-------------------------------|-----------|
| **F1** | `cuNxon_kernels.cu:670-671` | `adapt += (-adapt/τ + \|s\|)·dt` | `adapt += (dt/τ)·(-adapt + 0.1·\|s\|)` | **high** — spike drive ~**1000×** too large (τ=100); autoreceptor uses `\|s\|` not signed `s` so it loses its sign |
| **F2** | `cuNxon_kernels.cu:577` | membrane mixes toward `g_NA·D_scaled` | mixes toward `raw_input = g_NA·D_scaled + ext + osc_drive − adapt + spont` | **high** — oscillator drive & adaptation feedback never enter U directly (cuNxon computes `raw_in` for the DSN buffer but not the membrane target) |
| **F3** | `cuNxon_kernels.cu:592` | CTSN `phi = tanh(γ·D_raw + β)` | `tanh(γ·raw_input + β)` | med-high — same root as F2 |
| **F4** | `cuNxon_kernels.cu:531-533` vs `cuNxon.cu:487` | kernel built `[1,2,3,4]/10`, indexed `kernel[0]·newest` | reference `kernel[0]·oldest` | **high** — recency weighting **reversed**; `alpha_t` differs by up to ~0.12 |
| **F5** | `cuNxon_kernels.cu:662` | `firing_rate_avg` updated **after** readout with new `s` | updated **at top** with previous `s` | low-med — one-step EMA phase offset |
| **F6** | `cuNxon_kernels.cu:622-655` | threshold-band sign structure differs | — | **NOT a bug**: deliberate, commented ("no quiet neurons" fix) |

Also noted (clarifies F2): the membrane kernel's `ext` term (`cuNxon_kernels.cu:513-515`) is only
read for INPUT-type neurons, which return early — so external input reaches hidden/output neurons
*only* via input-neuron→synapse paths, never the direct `external_input` term the reference also
applies to hidden neurons.

### Verified **consistent** (no divergence — don't re-audit)
MSTH 4-loop (ultrafast/fast/medium/slow, incl. `clamp[0.5,2.0]`); `D_scaled = D·medium_gain`;
`g_NA = 1 + 0.5·β1 + 0.2·α2`; DSN `alpha = sigmoid(−conv)` sign; dendritic supralinearity
(`|σ|>θ ? sign·|σ|^γ : σ`); ChronoPlastic ω/trace equations; receptor sigmoid form.

## Disposition

These are **upstream** cuNxon characteristics (present before this fork). This fork does **not**
alter the engine's math — its mandate is faithful, behaviour-preserving optimisation plus
memory-safety fixes. The divergences here are recorded for upstream review.
