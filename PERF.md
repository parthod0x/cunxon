# cuNxon step-loop optimization — results

A set of **behaviour-preserving, API-unchanged** optimizations to the cuNxon
per-step pipeline (`step_impl` in `src/cuNxon.cu`), delivering a validated
**~1.3–1.4× train-step throughput** improvement on an NVIDIA T4, with the engine's
numerical behaviour provably unchanged.

Fork of DavidVivancos/Neuraxon `cuNxon/` (MIT). Each change is a self-contained,
reviewable commit; none alters the public API.

## What changed

1. **Device-resident activity stats** (`perf(step)`). Each step, per sphere, the
   orchestrator did `cudaMalloc → stats kernel → D2H copy → cudaStreamSynchronize
   → cudaFree`, purely to divide 3 floats by `n_total` on the host and pass them
   straight back into the neuromodulator kernel on the *same stream*. The host
   never otherwise reads them, so the sync was pure waste that blocked each
   sphere's stream against the CPU every step. Now the 3 reductions live in a
   persistent `SphereDev::d_stats`, the neuromod kernel forms the means
   on-device, and the per-step malloc/free/D2H/sync are gone.

2. **Bit-exact on-device division** (`fix(neuromod)`). The on-device mean uses
   `sum / n_total` (not a reciprocal multiply), matching the original host-side
   division exactly so the result is bit-identical in a prec-div build.

3. **Host-cached sensory port IDs** (`perf(step)`). Phase A copied each sphere's
   sensory port-ID array device→host with a *blocking* `cudaMemcpy` on every step
   that supplies input (i.e. every step in typical use), only to scatter the
   external inputs. The IDs are static after `SetSphereInterface`, so they're now
   cached host-side on first use (re-synced if they ever disagree with
   `n_port_in_sensory`, e.g. after `NetworkLoad`). One more per-step host barrier
   removed on the common path.

## Validation

Both correctness and performance are measured by `bench/run_colab.sh`, which
builds the upstream baseline and the refactor in parallel git worktrees.

### Equivalence (correctness)

cuNxon is **not** bit-reproducible: its scatter kernels and the activity-stat
reduction use floating-point `atomicAdd`, which is non-associative, so the *same
binary* diverges run-to-run and the difference amplifies through the trinary
thresholding. A byte-exact hash therefore gives false failures. Instead the gate
measures the engine's intrinsic run-to-run **noise floor** (run `base` twice,
`max|ΔU|`) and requires the refactor's divergence from base to stay within it,
across a 1→200-step horizon sweep. Built in a prec-div (non-`--use_fast_math`)
configuration so host-vs-device division is IEEE.

Result (T4): **PASSED** at every horizon. At the 1-step horizon
`base|ref maxDU = 0.000e+00` — bit-identical before any amplification — proving
the refactor introduces zero numerical change; at 200 steps the refactor's
divergence is *smaller* than base's own noise floor.

### Performance (T4, Release / `--use_fast_math`)

7 interleaved base/ref measurements per sphere count, 800 steps each, median
[min–max]:

| spheres | base steps/s      | ref steps/s        | speedup |
|--------:|-------------------|--------------------|:-------:|
| 1       | 7044 [5955–7492]  | 8989 [7565–9755]   | 1.28×   |
| 2       | 5520 [4818–5720]  | 7577 [6995–7701]   | 1.37×   |
| 4       | 3032 [2483–3146]  | 4369 [3189–4393]   | 1.44×   |
| 8       | 1619 [1259–1676]  | 2250 [1644–2304]   | 1.39×   |

The base/ref ranges separate (base's best ≲ ref's worst at 1/2/4 spheres), so the
win survives the shared-GPU variance rather than being a lucky sample.

### Independent re-verification — drift-cancelling paired method

The table above times base and ref in *separate* passes, which on a shared-tenant
GPU lets slow throughput drift blur the comparison. `bench/perf_verify.sh`
re-measures with base and ref **adjacent in time** across 21 reps and reports the
median of the **per-rep paired ratio** `ref/base` — drift cancels within each
pair — plus a sign-test win-rate. On a T4 (baseline = the upstream-import commit)
this confirms the speedup is a property of the code, not of the sampling window:

| spheres | paired ratio ref/base | ref faster in |
|--------:|:---------------------:|:-------------:|
| 1       | 1.36×                 | 21 / 21 reps  |
| 2       | 1.37×                 | 21 / 21 reps  |
| 4       | 1.41×                 | 21 / 21 reps  |
| 8       | 1.36×                 | 20 / 21 reps  |

The fork is faster in essentially *every* rep, so the ~1.3–1.4× is reproducible
under proper noise control, independent of the separate-pass table above.

## Follow-up: event-based intra-step sync

The step orchestrator still blocked the host twice *mid*-step — once to wait for
all spheres' phases A–D before the inter-sphere phase, once to wait for that
phase before F–H. Only the inter-sphere hand-off actually crosses streams, so
those `cudaStreamSynchronize` barriers are now expressed with CUDA events
(`cudaEventRecord` + `cudaStreamWaitEvent`); with no links no synchronisation is
emitted at all. `Step*` stays **synchronous** (the end-of-step
`cudaDeviceSynchronize` is untouched), so the API contract is unchanged, and the
equivalence gate confirms results are identical.

Measured incrementally (this change vs the table above, paired drift-cancelling,
21 reps, T4):

| spheres | ratio (events / barriers) | faster in |
|--------:|:-------------------------:|:---------:|
| 1 (no links) | **1.09×** | 16 / 21 |
| 2       | **1.06×**                 | 16 / 21 |
| 4       | 1.03×                     | 15 / 21 |
| 8       | 1.00× (neutral)           | 12 / 21 |

So removing the host barriers is a real win for low sphere counts (the common
case) and a wash at high counts, with no regression anywhere. (A follow-up that
made the events **persistent** — recorded once at finalise instead of per step —
was tested and measured neutral: the per-step event create/destroy was never the
bottleneck, so the high-sphere case is compute-bound rather than host-bound. It
was not merged.)

## Graph-accelerated inference

For the single-sphere, no-links case there is no inter-sphere phase and no events
at all — just a fixed sequence of ~8 kernels and 3 memsets per step. That makes it
capturable into a **CUDA graph**: `cunxonNetworkStepInfer` captures the forward
sequence once and replays it with a single `cudaGraphLaunch` thereafter, removing
the per-launch CPU dispatch overhead. Opt-in via the context flag
`CUNXON_CTX_ENABLE_STEP_GRAPH`; the external-input prep and the energy read-back
stay on the host outside the graph, and the launches/grids match `step_impl`
exactly. `step_impl` and `StepTrain` are untouched, so the default path is
unchanged.

`bench/graph_bench.cu` validates it directly (the main equivalence gate exercises
`StepTrain`, not this path): the direct-vs-graph divergence equals the engine's
own direct-vs-direct FP-atomic noise floor (numerically identical), and the paired
perf is:

| single sphere (8/256/8) | graph / direct `StepInfer` | faster in |
|:-----------------------:|:--------------------------:|:---------:|
| inference step          | **1.12×**                  | 15 / 15 reps |

A real, consistent ~12% for frozen-weights inference, verified equivalent, with
zero effect on the default (training / multi-sphere) path. Capturing the training
step (per-step RNG seed + structural-plasticity topology changes) or the
multi-sphere path (cross-stream capture) would be substantially harder and is left
as future work.

## Deliberately not done

Removing the remaining *internal* end-of-step `cudaDeviceSynchronize` would make
`Step*` asynchronous — an observable API-contract change — and relies on
non-blocking-stream accessor-sync surgery with race surface the equivalence gate
cannot fully cover. That is intentionally left out to keep the public contract
and readout semantics identical.
