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

## Deliberately not done

Removing the remaining *internal* end-of-step `cudaDeviceSynchronize` would make
`Step*` asynchronous — an observable API-contract change — and relies on
non-blocking-stream accessor-sync surgery with race surface the equivalence gate
cannot fully cover. The flat speedup across sphere counts shows the remaining
headroom is small, and the measurement noise (±15–20%) would make a further ~1.1×
hard to claim credibly. The clean, API-preserving win above is the better,
upstreamable outcome. (An event-based intra-step sync rework that keeps `Step*`
synchronous is the right path if that headroom is ever pursued.)
